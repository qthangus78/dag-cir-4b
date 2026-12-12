"""Greedy BF16 Transformers generation for the offline CIRR candidate judge."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import time
from typing import Any


def load_qwen(snapshot: Path):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(snapshot), torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
    ).eval()
    if model.dtype != torch.bfloat16:
        raise RuntimeError(f"Qwen expected BF16, got {model.dtype}")
    torch.cuda.reset_peak_memory_stats()
    return (torch, processor, model), time.perf_counter() - t0


@dataclass(slots=True)
class GenerationRequest:
    key: str
    messages: list[dict]
    image_ids: list[str | None]
    max_tokens: int
    first_token_options: tuple[str, ...] = ()


@dataclass(slots=True)
class Completion:
    text: str
    generated_tokens: int
    prompt_tokens: int
    finish_reason: str
    elapsed_seconds: float
    batch_size: int | None = None
    cached_prompt_tokens: int | None = None
    first_token_probabilities: dict[str, float] | None = None
    first_token_text: str | None = None


class FirstTokenProbabilities:
    def __init__(self, tokenizer: Any, options: tuple[str, ...]) -> None:
        self.ids = {}
        self.rows = None
        for label in options:
            ids = set()
            for prefix in ("", " ", "\n"):
                encoded = tokenizer.encode(prefix + label, add_special_tokens=False)
                if len(encoded) == 1 and tokenizer.decode(encoded).strip() == label:
                    ids.add(encoded[0])
            if not ids:
                raise ValueError(f"No single-token completion for {label!r}")
            self.ids[label] = sorted(ids)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.rows is None:
            # Compute one normalized distribution to avoid rounding each label's normalizer separately.
            probabilities = scores.double().softmax(dim=-1)
            self.rows = {
                label: probabilities[:, ids].sum(dim=-1).clamp_max(1).tolist()
                for label, ids in self.ids.items()
            }
        return scores

    def result(self, index: int) -> dict[str, float] | None:
        if self.rows is None:
            return None
        return {label: probabilities[index] for label, probabilities in self.rows.items()}


class TransformersGenerator:
    def __init__(self, snapshot: Path, config: dict) -> None:
        self.runtime, _ = load_qwen(snapshot)
        self.runtime[1].tokenizer.padding_side = "left"
        self.batch_size = config["main_batch_size"]
        self.recheck_batch_size = config.get("recheck_batch_size", 1)
        self.retry_oom = config.get("retry_oom", True)

    def inspect_model(self, inspect: Any) -> Any:
        return inspect(self.runtime[2])

    def metrics(self) -> dict:
        return {}

    def generate(self, requests: Iterable[GenerationRequest], *, focused: bool) -> Iterator[tuple[str, Completion]]:
        pending = iter(requests)
        batch_size = self.recheck_batch_size if focused else self.batch_size
        while batch := list(islice(pending, batch_size)):
            yield from self._batch(batch)

    def _batch(self, batch: list[GenerationRequest]) -> Iterator[tuple[str, Completion]]:
        torch, processor, model = self.runtime
        max_tokens = batch[0].max_tokens
        options = batch[0].first_token_options
        if any((item.max_tokens, item.first_token_options) != (max_tokens, options) for item in batch):
            raise ValueError("Batch requests must use the same token cap and first-token options")
        capture = FirstTokenProbabilities(processor.tokenizer, options) if options else None
        extra = {"logits_processor": [capture]} if capture else {}
        start = time.perf_counter()
        inputs = processor.apply_chat_template(
            [item.messages for item in batch], tokenize=True, add_generation_prompt=True,
            return_dict=True, padding=True, return_tensors="pt",
        )
        try:
            inputs = inputs.to("cuda:0")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1, **extra)
        except torch.OutOfMemoryError:
            if len(batch) == 1 or not self.retry_oom:
                raise
        else:
            generated = output[:, inputs.input_ids.shape[1]:]
            decoded = processor.batch_decode(generated, skip_special_tokens=True)
            prompt_counts = inputs.attention_mask.sum(dim=1).tolist()
            elapsed = time.perf_counter() - start
            eos = model.generation_config.eos_token_id
            stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            rows = zip(batch, decoded, generated.tolist(), prompt_counts, strict=True)
            for index, (item, raw, token_ids, prompt_count) in enumerate(rows):
                # Stop at the first EOS, excluding padding and counting the EOS itself as a decode step.
                stop = next((index for index, token in enumerate(token_ids) if token in stop_ids), None)
                yield item.key, Completion(raw, len(token_ids) if stop is None else stop + 1,
                                           prompt_count, "length" if stop is None else "stop", elapsed, len(batch),
                                           first_token_probabilities=capture.result(index) if capture else None,
                                           first_token_text=processor.tokenizer.decode(token_ids[:1]) if capture else None)
            return
        del inputs
        torch.cuda.empty_cache()
        mid = len(batch) // 2
        yield from self._batch(batch[:mid])
        yield from self._batch(batch[mid:])
