"""Batched offline mining on the pinned Transformers 4.57.6 runtime."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import math
from typing import Any, Iterator

import numpy as np
from PIL import Image
import torch

from lora_vision import Cache, Pair, Scorer


def limits(settings: dict[str, Any]) -> dict[str, int]:
    free = torch.cuda.mem_get_info()[0] / (1 << 30)
    tier = max((row for row in settings["tiers"] if row["free_gib"] <= free), key=lambda r: r["free_gib"])
    print(f"Free VRAM {free:.1f} GiB, limits {tier}", flush=True)
    return tier


def encode_s1(model: Any, processor: Any, paths: list[str], prompts: list[str], batch: int,
              prefetch: bool, report: dict[str, Any]) -> np.ndarray:
    """Overlap one CPU batch with CUDA. On OOM restart at the first uncommitted image."""
    device = model.get_input_embeddings().weight.device
    vectors = []
    offset = 0
    report.update(initial_batch=batch, retries=0)

    def decode(path: str) -> Image.Image:
        with Image.open(path) as image:
            return image.resize((512, 512)).convert("RGB")

    with ThreadPoolExecutor(max_workers=4) as pool, ThreadPoolExecutor(max_workers=1) as stage, torch.inference_mode():
        def prepare(start: int, size: int) -> Any:
            images = list(pool.map(decode, paths[start:start + size]))
            return processor(images=images, text=prompts[start:start + size], return_tensors="pt", padding=True)

        def forward(inputs: Any) -> np.ndarray:
            hidden = model.model(**inputs.to(device, dtype=torch.bfloat16), use_cache=False).last_hidden_state
            return torch.nn.functional.normalize(hidden[:, -1, :].float(), dim=-1).cpu().numpy()

        pending = None
        while offset < len(paths):
            inputs = pending.result() if pending else prepare(offset, batch)
            end = min(len(paths), offset + batch)
            pending = stage.submit(prepare, end, batch) if prefetch and end < len(paths) else None
            try:
                values = forward(inputs)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
            else:
                if len(values) != end - offset or not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) < 0.99):
                    raise RuntimeError(f"Invalid S1 embeddings starting at row {offset}")
                vectors.append(values)
                offset = end
                del inputs
                continue
            del inputs
            if pending and not pending.cancel():
                pending.result()
            pending = None
            batch = max(1, batch // 2)
            report["retries"] += 1
            torch.cuda.empty_cache()
            print(f"S1 OOM at {offset}, retrying with batch {batch}", flush=True)
    report["final_batch"] = batch
    return np.concatenate(vectors)


class _RepeatedImages:
    """Normalize each decoded image just once per direct batch (Transformers 4.57)."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.merge_size = processor.merge_size

    def __call__(self, images: list[Image.Image], **kwargs: Any) -> Any:
        unique = {id(image): image for image in images}
        if len(unique) == len(images):
            return self.processor(images=images, **kwargs)
        batch = self.processor(images=list(unique.values()), **kwargs)
        grids = batch["image_grid_thw"]
        pixels = batch["pixel_values"].split(grids.prod(dim=1).tolist())
        indices = {key: i for i, key in enumerate(unique)}
        order = [indices[id(image)] for image in images]
        batch["image_grid_thw"] = grids[order]
        batch["pixel_values"] = torch.cat([pixels[i] for i in order])
        return batch


class MiningScorer(Scorer):
    """Use the original 8B model's RoPE, DeepStack injection and BF16 yes/no weight."""

    parity_fields = ("input_ids", "attention_mask", "image_grid_thw")

    def __init__(self, reranker: Any, cfg: dict[str, Any], keys: dict[str, str]) -> None:
        super().__init__(reranker, cfg, keys)
        self.decoded: dict[str, Image.Image] = {}
        self.query_stats: Counter[str] = Counter()
        self.direct_processor = copy(self.processor)
        self.direct_processor.image_processor = _RepeatedImages(self.processor.image_processor)

    def prepare_images(self, pairs: list[Pair]) -> Any:
        if not self.decoded or not any(len(pair.images) > 2 for pair in pairs):
            return super().prepare_images(pairs)
        return self.direct_processor(text=[self.prompt(p)[0] for p in pairs],
                                     images=[self.decoded[path] for p in pairs for path in p.images],
                                     padding=True, pad_to_multiple_of=8, do_resize=False, return_tensors="pt")

    def close_lead(self, scores: list[float]) -> bool:
        """Recheck a close lead if the two logit tolerance intervals overlap."""
        def tolerance(value: float) -> float:
            return self.cfg["cache_atol"] + self.cfg["cache_rtol"] * abs(value)

        if not all(math.isfinite(value) for value in scores):
            raise ValueError("Non-finite teacher logit")
        best, second = sorted(scores, reverse=True)[:2]
        return best - second <= tolerance(best) + tolerance(second)

    def score(self, pairs: list[Pair], cache: Cache, budget: int, limit: int
              ) -> Iterator[tuple[list[Pair], torch.Tensor, int, int]]:
        """Gate multi-reference cache reuse per query, never for a whole dataset."""
        single = [p for p in pairs if len(p.images) <= 2]
        if single:
            yield from super().score(single, cache, budget, limit)
        groups: dict[str, list[Pair]] = {}
        for p in pairs:
            if len(p.images) > 2:
                groups.setdefault(p.key[0], []).append(p)
        if not groups:
            return
        self.decoded.clear()

        # Test just the first candidate before spending VRAM on the rest.
        probes = [group[0] for group in groups.values() if len(group) > 1]
        features = self.features(probes, cache) if probes else {}
        cached, direct = [], []
        stats: Counter[str] = Counter()
        lengths = [len(self.expand(p, features)) for p in probes]
        accepted = set()
        checked: dict[str, list[float]] = {}
        for indices in self.partition(probes, lengths, budget, limit):
            chunk = [probes[i] for i in indices]
            standard = self.standard(chunk)
            staged = self.transfer(self.stage(chunk, features))
            baseline = self.logits(standard)
            inputs_match = all(torch.equal(standard[k], staged[k]) for k in self.parity_fields)
            if inputs_match:
                passed = torch.isclose(baseline, self.logits(staged),
                                       atol=self.cfg["cache_atol"], rtol=self.cfg["cache_rtol"])
                accepted.update(p.key[0] for p, ok in zip(chunk, passed.tolist(), strict=True) if ok)
                for p, value in zip(chunk, baseline.tolist(), strict=True):
                    if p.key[0] in accepted:
                        checked[p.key[0]] = [value]
            else:
                stats["input_mismatches"] += len(chunk)
            # Always keep the direct probe score, including on a failed check.
            yield chunk, baseline, sum(lengths[i] for i in indices), standard["input_ids"].numel()
            del standard, staged, baseline
        stats.update(accepted=len(accepted), rejected=len(probes) - len(accepted))
        for key, group in groups.items():
            (cached if key in accepted else direct).extend(group[1:] if len(group) > 1 else group)

        if cached:
            # Keep exactly the reference tensors that passed, even if the LRU evicts them.
            missing = [Pair(p.key, (p.images[-1],), p.text) for p in cached if p.images[-1] not in features]
            if missing:
                features.update(self.features(missing, cache))
            # Only retain scalar logits, never the staged image tensors.
            chunks = list(self._score_group(cached, features, budget, limit))
            for chunk, logits, _, _ in chunks:
                for p, value in zip(chunk, logits.tolist(), strict=True):
                    checked[p.key[0]].append(value)
            # A different candidate may move into the lead after rescoring.
            # Keep all remaining scores for an ambiguous query on the same path.
            ambiguous = {key for key, scores in checked.items() if self.close_lead(scores)}
            stats["rechecked_pairs"] = sum(len(groups[key]) - 1 for key in ambiguous)
            for chunk, logits, used, total in chunks:
                keep = [i for i, p in enumerate(chunk) if p.key[0] not in ambiguous]
                direct.extend(p for p in chunk if p.key[0] in ambiguous)
                yield [chunk[i] for i in keep], logits[keep] if len(keep) != len(chunk) else logits, used, total
        del features
        if direct:
            yield from self._score_group(direct, None, budget, limit)
        stats.update(cached_pairs=len(cached) - stats["rechecked_pairs"], direct_pairs=len(direct) + len(probes))
        self.query_stats.update(stats)

    def pack_features(self, values: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        """Send each repeated visual tensor once, then restore the prompt order on CUDA."""
        unique = tuple(dict.fromkeys(values))
        packed = super().pack_features(unique)
        if len(unique) != len(values):
            offsets = {}
            start = 0
            for tensor in unique:
                end = start + tensor.shape[1]
                offsets[tensor] = torch.arange(start, end)
                start = end
            packed["vision_order"] = torch.cat([offsets[v] for v in values]).pin_memory()
        return packed

    def direct_lengths(self, pairs: list[Pair]) -> list[int]:
        # Failed parity still permits length bucketing. fetch_image has already
        # resized to multiples of the Qwen patch and spatial merge factors.
        paths = list(dict.fromkeys(path for pair in pairs for path in pair.images))
        self.decoded = dict(zip(paths, self.pool.map(super().fetch, paths), strict=True))
        sizes = {path: image.width * image.height // 1024 for path, image in self.decoded.items()}
        return [len(self.prompt(p)[1]) + sum(sizes[path] - 1 for path in p.images) for p in pairs]

    def fetch(self, path: str) -> Image.Image:
        return self.decoded[path] if path in self.decoded else super().fetch(path)

    def encode_images(self, pixels: torch.Tensor, grids: torch.Tensor) -> tuple[Any, ...]:
        pooled, deep = self.model.get_image_features(pixels, grids)
        sizes = [len(tensor) for tensor in pooled]
        return (pooled, *(layer.split(sizes) for layer in deep))

    @staticmethod
    def transfer(staged: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: v.cuda(non_blocking=True) for k, v in staged.items() if k != "mm_token_type_ids"}
        if "vision_order" in batch:
            batch["features"] = batch["features"].index_select(1, batch.pop("vision_order"))
        return batch

    def logits(self, batch: dict[str, Any]) -> torch.Tensor:
        features = batch.get("features")
        if features is None:
            hidden = self.model(**batch, use_cache=False).last_hidden_state
        else:
            # 4.57 passes pixel_values through get_image_features before merging.
            # Only the CUDA caller runs the model. Restore the method even on OOM.
            inputs = {k: v for k, v in batch.items() if k != "features"}
            self.model.get_image_features = lambda pixels, grids: ((pixels[0],), list(pixels[1:]))
            try:
                hidden = self.model(**inputs, pixel_values=features, use_cache=False).last_hidden_state
            finally:
                del self.model.get_image_features
        return hidden[:, -1].float() @ self.r._score_weight


def score_windows(reranker: Any, jobs: list[tuple[list[str], str, list[str]]], settings: dict[str, Any],
                  report: dict[str, Any]) -> Iterator[list[float]]:
    """Restore each score to its original query and S1 rank before yielding a window."""
    tier = limits(settings)
    budget, limit = tier["tokens"], tier["pairs"]
    keys = {path: path for refs, _, candidates in jobs for path in (*refs, *candidates)}
    scorer = MiningScorer(reranker, {**settings, "vision_batch": tier["vision_batch"]}, keys)
    cache = Cache(None, settings, [])
    report.update(initial=tier, retries=0, padded_tokens=0, tokens=0, batches=0)

    @torch.inference_mode()
    def evaluate(pairs: list[Pair]) -> dict[tuple[str, str], float]:
        result = {}
        tokens = padded = batches = 0
        for chunk, logits, used, total in scorer.score(pairs, cache, budget, limit):
            for pair, value in zip(chunk, torch.sigmoid(logits).cpu().tolist(), strict=True):
                result[pair.key] = value
            tokens += used
            padded += total
            batches += 1
        if len(result) != len(pairs):
            raise ValueError("Incomplete reranking window")
        report["tokens"] += tokens
        report["padded_tokens"] += padded
        report["batches"] += batches
        return result

    window = settings["query_window"]
    try:
        for start in range(0, len(jobs), window):
            group = jobs[start:start + window]
            pairs = [Pair((str(i), str(j)), (*refs, path), text)
                     for i, (refs, text, candidates) in enumerate(group) for j, path in enumerate(candidates)]
            longest = max(len(scorer.prompt(p)[1]) + len(p.images) * (reranker.max_pixels // 1024 - 1)
                          for p in pairs)
            floor = (longest + 7) // 8 * 8
            while True:
                try:
                    scores = evaluate(pairs)
                    break
                except torch.cuda.OutOfMemoryError:
                    if limit == scorer.vision_batch == 1:
                        raise
                finally:
                    scorer.decoded.clear()
                limit = max(1, limit // 2)
                scorer.vision_batch = max(1, scorer.vision_batch // 2)
                budget = max(floor, budget // 2)
                report["retries"] += 1
                torch.cuda.empty_cache()
                print(f"8B OOM at query {start}, retrying {limit} pairs / {budget} tokens", flush=True)
            report.update(pairs_limit=limit, token_budget=budget, vision_batch=scorer.vision_batch,
                          cache_by_refs=scorer.cache_by_refs, cache_bytes=cache.size, hits=scorer.hits,
                          lookups=scorer.lookups, vision_sec=scorer.seconds)
            if scorer.query_stats:
                report["multi_ref_cache"] = dict(scorer.query_stats)
                print(f"Multi-reference cache: {report['multi_ref_cache']}", flush=True)
            for i, (_, _, candidates) in enumerate(group):
                yield [scores[str(i), str(j)] for j in range(len(candidates))]
    finally:
        scorer.staging.shutdown()
        scorer.pool.shutdown()
