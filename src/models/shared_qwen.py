"""Pinned Qwen retrieval and the live modules shared with the verifier."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models.backbones import BaseMultimodalBackbone
from src.models.param_auditor import PipelineComplianceAuditor

EMBEDDING_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
EMBEDDING_REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
RERANKER_REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
EMBEDDING_PARAMETERS = 2_127_532_032
EMBEDDING_DIM = 2048
SHARED_VISION_PARAMETERS = 406_957_056
SHARED_TOKEN_PARAMETERS = 311_164_928
LICENSE = "Apache-2.0"


def qwen_device_and_dtype(device: str, dtype: str) -> tuple[str, Any]:
    import torch

    if device not in ("cpu", "cuda"):
        raise ValueError("Qwen device must be cpu or cuda.")
    if dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError("Qwen dtype must be bfloat16, float16 or float32.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set retriever.device to cpu for a real CPU run.")
    if device == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This GPU requires float16 or float32 for both Qwen stages.")
    return device, getattr(torch, dtype)


def shared_qwen_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("shared_qwen", {}).get("enabled", False))


def validate_shared_qwen_config(config: dict[str, Any]) -> None:
    retriever = config.get("retriever", {})
    reranker = config.get("reranker", {})
    if (
        (retriever.get("backbone_name"), retriever.get("revision")) != (EMBEDDING_MODEL, EMBEDDING_REVISION)
        or (reranker.get("model_name"), reranker.get("revision")) != (RERANKER_MODEL, RERANKER_REVISION)
    ):
        raise ValueError("Shared Qwen requires the two verified model IDs and full revisions.")
    if retriever.get("dtype") != reranker.get("dtype"):
        raise ValueError("The Qwen models must use the same dtype to share weights.")
    if not reranker.get("enabled", True):
        raise ValueError("Shared Qwen requires the verifier to be enabled.")
    if retriever.get("embed_dim", EMBEDDING_DIM) != EMBEDDING_DIM:
        raise ValueError("Shared Qwen requires native 2048-dimensional gallery and query vectors.")
    if retriever.get("dag_head", {}).get("enabled", True) or retriever.get("multi_reference_rrf", {}).get("enabled", False):
        raise ValueError("Shared Qwen uses native joint retrieval for all references.")


class QwenEmbeddingBackbone(BaseMultimodalBackbone):
    """Runs Huy's native image/text embedding with a single joint query for all references."""

    model_name = EMBEDDING_MODEL
    license_name = LICENSE
    declared_params = EMBEDDING_PARAMETERS
    embed_dim = EMBEDDING_DIM

    def __init__(self, config: dict[str, Any]) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.revision = str(config["revision"])
        self.device, dtype = qwen_device_and_dtype(
            str(config.get("device", "cuda")), str(config.get("dtype", "bfloat16"))
        )
        self.min_pixels = int(config["min_pixels"])
        self.max_pixels = int(config["max_pixels"])
        self.max_length = int(config["text_max_length"])
        self.image_loader_workers = max(1, int(config.get("image_loader_workers", 1)))
        self.instruction = str(config["instruction"])
        self.default_instruction = str(config["gallery_instruction"])
        # This signature covers the indexed representation. Revise it if gallery encoding changes.
        settings = (str(dtype), self.min_pixels, self.max_pixels, self.max_length, self.default_instruction)
        signature = hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()[:16]
        self.index_signature = f"{self.model_name}@{self.revision}:{signature}"
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, revision=self.revision, padding_side="right", cache_dir=config.get("cache_dir")
        )
        checkpoint = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name, revision=self.revision, torch_dtype=dtype, attn_implementation="sdpa",
            cache_dir=config.get("cache_dir"),
        )
        self.torch_module = checkpoint.model.eval().to(self.device)

    def _messages(self, paths: list[str], text: str, instruction: str) -> list[dict[str, Any]]:
        content = [
            {
                "type": "image", "image": str(Path(path).resolve()),
                "min_pixels": self.min_pixels, "max_pixels": self.max_pixels,
            }
            for path in paths
        ]
        if text or not paths:
            content.append({"type": "text", "text": text or "NULL"})
        return [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content},
        ]

    def _encode(self, conversations: list[list[dict[str, Any]]], batch_size: int) -> np.ndarray:
        import torch
        from qwen_vl_utils import extract_vision_info, fetch_image

        if batch_size < 1:
            raise ValueError("Qwen embedding batch size must be positive.")
        if not conversations:
            return np.empty((0, self.embed_dim), dtype=np.float32)

        def prepare(start: int, workers: ThreadPoolExecutor | None) -> Any:
            batch = conversations[start : start + batch_size]
            text = self.processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
            load_image = partial(fetch_image, image_patch_size=16)
            image_items = extract_vision_info(batch)
            images = list(workers.map(load_image, image_items) if workers else map(load_image, image_items))
            return self.processor(
                text=text, images=images or None, padding=True, truncation=True, max_length=self.max_length,
                do_resize=False, return_tensors="pt",
            )

        vectors = []
        starts = range(0, len(conversations), batch_size)
        with ExitStack() as stack, torch.inference_mode():
            workers = prefetch = None
            if self.device == "cuda" and self.image_loader_workers > 1:
                workers = stack.enter_context(ThreadPoolExecutor(max_workers=self.image_loader_workers))
                if len(starts) > 1:
                    prefetch = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            pending = prefetch.submit(prepare, starts[0], workers) if prefetch else None
            for i, start in enumerate(starts):
                inputs = (pending.result() if pending else prepare(start, workers)).to(self.device)
                if prefetch and i + 1 < len(starts):
                    pending = prefetch.submit(prepare, starts[i + 1], workers)
                hidden = self.torch_module(**inputs, use_cache=False).last_hidden_state
                mask = inputs.attention_mask.long()
                columns = mask.shape[1] - 1 - mask.flip(dims=[1]).argmax(dim=1)
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                vectors.append(torch.nn.functional.normalize(hidden[rows, columns], dim=-1).float().cpu().numpy())
        return np.concatenate(vectors)

    def encode_images(self, image_paths: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode([self._messages([path], "", self.default_instruction) for path in image_paths], batch_size)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode([self._messages([], text, self.default_instruction) for text in texts], batch_size)

    def encode_query(self, reference_paths: list[str], text: str) -> np.ndarray:
        return self.encode_queries([(reference_paths, text)], batch_size=1)[0]

    def encode_queries(self, queries: list[tuple[list[str], str]], batch_size: int) -> np.ndarray:
        return self._encode([self._messages(paths, text, self.instruction) for paths, text in queries], batch_size)


def bind_shared_qwen(embedding: Any, reranker: Any) -> None:
    """Attach two checked modules by identity before the reranker moves to its device."""
    import torch

    pairs = (
        (embedding.visual, reranker.model.visual),
        (embedding.language_model.embed_tokens, reranker.model.language_model.embed_tokens),
    )
    for shared, original in pairs:
        original_state = original.state_dict()
        shared_state = shared.state_dict()
        if original_state.keys() != shared_state.keys():
            raise ValueError("Qwen shared modules have different state keys.")
        for key, current in original_state.items():
            expected = shared_state[key]
            if current.shape != expected.shape or current.dtype != expected.dtype:
                raise ValueError(f"Qwen shared tensor {key} has a different shape or dtype.")
            for actual_part, expected_part in zip(current.reshape(-1).split(1 << 21), expected.reshape(-1).split(1 << 21)):
                if not torch.equal(actual_part, expected_part.to(actual_part.device)):
                    raise ValueError(f"Qwen shared tensor {key} differs between the pinned models.")
    original_tokens = reranker.model.language_model.embed_tokens
    if reranker.lm_head.weight is not original_tokens.weight:
        raise ValueError("The reranker output head must be tied to its token embedding.")
    reranker.model.visual = embedding.visual
    reranker.model.language_model.embed_tokens = embedding.language_model.embed_tokens
    reranker.lm_head.weight = embedding.language_model.embed_tokens.weight


def register_shared_qwen(
    auditor: PipelineComplianceAuditor, embedding: Any, reranker: Any, dtype: str
) -> None:
    """Partition live parameters into disjoint, separately auditable components."""
    from torch.nn import ParameterList

    visual = embedding.visual
    tokens = embedding.language_model.embed_tokens
    if (
        reranker.model.visual is not visual
        or reranker.model.language_model.embed_tokens is not tokens
        or reranker.lm_head.weight is not tokens.weight
    ):
        raise ValueError("Both Qwen stages must reference the same shared modules and output weight.")
    shared_ids = {id(p) for p in (*visual.parameters(), *tokens.parameters())}
    embed_params = list(embedding.parameters())
    rerank_params = list(reranker.parameters())
    if {id(p) for p in embed_params} & {id(p) for p in rerank_params} != shared_ids:
        raise ValueError("The Qwen stages have an unexpected parameter overlap.")

    def private(parameters: list[Any]) -> ParameterList:
        return ParameterList([parameter for parameter in parameters if id(parameter) not in shared_ids])

    decoder_params = EMBEDDING_PARAMETERS - SHARED_VISION_PARAMETERS - SHARED_TOKEN_PARAMETERS
    audited = (
        ("Shared Qwen image encoder", f"{EMBEDDING_MODEL} + {RERANKER_MODEL}", visual, SHARED_VISION_PARAMETERS),
        ("Shared Qwen token embedding and tied output head", f"{EMBEDDING_MODEL} + {RERANKER_MODEL}", tokens, SHARED_TOKEN_PARAMETERS),
        ("Stage-1 private decoder", f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}", private(embed_params), decoder_params),
        ("Stage-2 private decoder", f"{RERANKER_MODEL}@{RERANKER_REVISION}", private(rerank_params), decoder_params),
    )
    for role, name, module, expected in audited:
        count = auditor.count_pytorch_parameters(module)
        if count != expected:
            raise ValueError(f"{role} has {count} parameters, expected {expected} for the pinned weights.")
        auditor.register_component(role, name, LICENSE, expected, module, dtype)
