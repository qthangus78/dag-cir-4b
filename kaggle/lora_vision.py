"""Qwen3-VL cached vision path. Only frozen visual features cross update boundaries."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, TypeVar

import psutil
import torch

GiB = 1 << 30
T = TypeVar("T")
STORAGE_ERRORS = {errno.EROFS, errno.ENOSPC}
if hasattr(errno, "EDQUOT"):
    STORAGE_ERRORS.add(errno.EDQUOT)


@dataclass(slots=True)
class Pair:
    key: tuple[str, str]
    images: tuple[str, ...]
    text: str
    label: int = 0
    weight: float = 0.0


def batches(lengths: list[int], budget: int, limit: int) -> Iterator[list[int]]:
    batch = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        padded = (lengths[i] + 7) // 8 * 8
        if padded > budget:
            raise ValueError("Single prompt exceeds token budget")
        if batch and (len(batch) == limit or (len(batch) + 1) * padded > budget):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


class Cache:
    """Bounded LRU plus append-only shards in disposable storage."""

    def __init__(self, root: Path | None, cfg: dict[str, Any], priority: list[str]) -> None:
        self.root = root
        self.cap = cfg["cache_ram_gib"] * GiB
        self.shard = cfg["shard_mib"] << 20 if root is not None else 0
        self.allowed: set[str] = set()
        if root is not None and os.environ.get("CIR_VISION_RAM_ONLY") != "1":
            try:
                root.mkdir(parents=True, exist_ok=True)
                free = shutil.disk_usage(root).free
                count = max(0, (free - 12 * GiB) // (4 << 20)) if free < 140 * GiB else len(priority)
                self.allowed.update(priority[:count])
            except OSError as exc:
                self.disable_disk(exc)
        self.index: dict[str, tuple[Path, int, int, str, list[int]]] = {}
        self.ram: OrderedDict[str, tuple[list[int], torch.Tensor]] = OrderedDict()
        self.size = self.offset = self.part = 0

    def disable_disk(self, exc: OSError) -> None:
        if exc.errno not in STORAGE_ERRORS:
            raise exc
        self.allowed.clear()
        print(f"Vision cache {self.root}: disabled disk writes ({exc}), using bounded RAM", flush=True)

    def remember(self, key: str, grid: list[int], feature: torch.Tensor) -> None:
        limit = min(self.cap, max(0, psutil.virtual_memory().available // 3))
        self.ram[key] = grid, feature
        self.size += feature.nbytes
        while self.size > limit:
            self.size -= self.ram.popitem(last=False)[1][1].nbytes

    def put(self, key: str, grid: list[int], feature: torch.Tensor) -> None:
        if key in self.allowed:
            try:
                if shutil.disk_usage(self.root).free >= 6 * GiB:
                    self.append(key, grid, feature)
            except OSError as exc:
                self.disable_disk(exc)
        self.remember(key, grid, feature)

    def append(self, key: str, grid: list[int], feature: torch.Tensor) -> None:
        assert self.root is not None
        if self.offset + feature.nbytes > self.shard:
            self.part += 1
            self.offset = 0
        file = self.root / f"{self.part:05}.bin"
        raw = memoryview(feature.view(torch.uint16).numpy()).cast("B")
        digest = hashlib.sha256(raw).hexdigest()
        with file.open("ab" if self.offset else "wb") as stream:
            if stream.write(raw) != len(raw):
                raise OSError(errno.ENOSPC, "Short vision cache write")
        with (self.root / "index.jsonl").open("a") as stream:
            stream.write(json.dumps([key, file.name, self.offset, list(feature.shape), digest, grid]) + "\n")
        self.index[key] = file, self.offset, len(raw), digest, grid
        self.offset += len(raw)

    def get(self, key: str) -> tuple[list[int], torch.Tensor] | None:
        if key in self.ram:
            self.ram.move_to_end(key)
            return self.ram[key]
        if key not in self.index:
            return None
        file, start, size, digest, grid = self.index[key]
        raw = bytearray(size)
        with file.open("rb") as stream:
            stream.seek(start)
            if stream.readinto(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Corrupt vision shard")
        feature = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(4, math.prod(grid) // 4, -1)
        self.remember(key, grid, feature)
        return grid, feature


class Scorer:
    parity_fields = ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw")

    def __init__(self, reranker: Any, cfg: dict[str, Any], keys: dict[str, str]) -> None:
        self.r, self.cfg, self.keys = reranker, cfg, keys
        self.processor, self.model = reranker._processor, reranker.torch_module.model
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.prompts: dict[tuple[str, int], tuple[str, list[int]]] = {}
        self.pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1))
        self.staging = ThreadPoolExecutor(max_workers=1)
        self.cache_by_refs: dict[int, bool] = {}
        self.vision_batch = cfg.get("vision_batch", 16)
        self.hits = self.lookups = 0
        self.seconds = 0.0
        self.token = self.processor.image_token_id
        yes, no = [self.tokenizer.encode(s, add_special_tokens=False) for s in ("yes", "no")]
        if len(yes) != 1 or len(no) != 1 or yes == no:
            raise ValueError("Expected distinct single-token labels")
        head = reranker.torch_module.lm_head.weight.detach()
        self.weight = head[yes[0]].float() - head[no[0]].float()

    def prompt(self, pair: Pair) -> tuple[str, list[int]]:
        key = pair.text, len(pair.images)
        if key not in self.prompts:
            messages = self.r.build_messages(list(pair.images[:-1]), pair.text, pair.images[-1])
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if ids.count(self.token) != len(pair.images):
                raise ValueError("Image placeholder count changed")
            self.prompts[key] = text, ids
        return self.prompts[key]

    def fetch(self, path: str) -> Any:
        from qwen_vl_utils import fetch_image
        return fetch_image(self.r._image_item(path), image_patch_size=16)

    def prepare_images(self, pairs: list[Pair]) -> Any:
        texts = [self.prompt(p)[0] for p in pairs]
        paths = [path for pair in pairs for path in pair.images]
        if self.cfg.get("prefetch_images", False):
            unique = list(dict.fromkeys(paths))
            decoded = dict(zip(unique, self.pool.map(self.fetch, unique), strict=True))
            images = [decoded[path] for path in paths]
        else:
            images = list(self.pool.map(self.fetch, paths))
        return self.processor(text=texts, images=images, padding=True, pad_to_multiple_of=8,
                              do_resize=False, return_tensors="pt")

    def standard(self, pairs: list[Pair]) -> dict[str, Any]:
        return self.prepare_images(pairs).to("cuda")

    def prepared(self, chunks: list[list[T]], prepare: Callable[[list[T]], Any], ahead: bool) -> Iterator[Any]:
        """Keep at most one CPU batch ahead. Only the caller transfers tensors to CUDA."""
        if not ahead or len(chunks) < 2:
            yield from map(prepare, chunks)
            return
        pending = self.staging.submit(prepare, chunks[0])
        try:
            for i in range(len(chunks)):
                ready = pending.result()
                if i + 1 < len(chunks):
                    pending = self.staging.submit(prepare, chunks[i + 1])
                yield ready
                del ready
        finally:
            # An OOM retry must not race a still-running processor call.
            if not pending.cancel():
                pending.exception()

    @torch.no_grad()
    def features(self, pairs: list[Pair], cache: Cache) -> dict[str, tuple[list[int], torch.Tensor]]:
        start = time.monotonic()
        paths = {self.keys[path]: path for p in pairs for path in p.images}
        result = {}
        pending = {}
        for key, path in paths.items():
            item = cache.get(key)
            if item is None:
                pending[key] = self.pool.submit(self.fetch, path)
            else:
                result[key] = item
        self.lookups += len(paths)
        self.hits += len(result)
        images = {k: future.result() for k, future in pending.items()}
        keys = sorted(images, key=lambda k: math.prod(images[k].size))
        chunks = [keys[i:i+self.vision_batch] for i in range(0, len(keys), self.vision_batch)]

        def prepare(chunk: list[str]) -> Any:
            return self.processor.image_processor(images=[images[k] for k in chunk], do_resize=False, return_tensors="pt")

        inputs = self.prepared(chunks, prepare, self.cfg.get("prefetch_images", False))
        for chunk, batch in zip(chunks, inputs, strict=True):
            grids = batch.image_grid_thw.tolist()
            layers = self.encode_images(batch.pixel_values.pin_memory().cuda(non_blocking=True),
                                        batch.image_grid_thw.cuda())
            if len(layers) != 4:
                raise ValueError("Unexpected DeepStack depth")
            for k, grid, tensors in zip(chunk, grids, zip(*layers, strict=True), strict=True):
                value = torch.stack(tensors).to(device="cpu", dtype=torch.bfloat16).contiguous()
                if value.shape[1] != math.prod(grid) // 4:
                    raise ValueError("Invalid merged grid")
                result[k] = grid, value
                cache.put(k, grid, value)
        self.seconds += time.monotonic() - start
        return {path: result[self.keys[path]] for p in pairs for path in p.images}

    def encode_images(self, pixels: torch.Tensor, grids: torch.Tensor) -> tuple[Any, ...]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.get_image_features(pixels, grids, return_dict=True)
        return (out.pooler_output, *out.deepstack_features)

    def expand(self, pair: Pair, features: dict[str, Any]) -> list[int]:
        images = iter(pair.images)
        result = []
        for token in self.prompt(pair)[1]:
            if token == self.token:
                result.extend([token] * features[next(images)][1].shape[1])
            else:
                result.append(token)
        return result

    def stage(self, pairs: list[Pair], features: dict[str, Any]) -> dict[str, torch.Tensor]:
        ids = [self.expand(p, features) for p in pairs]
        width = (max(map(len, ids)) + 7) // 8 * 8
        tokens = torch.tensor([[self.tokenizer.pad_token_id] * (width - len(x)) + x for x in ids])
        mask = torch.arange(width)[None, :] >= width - torch.tensor(list(map(len, ids)))[:, None]
        grids, values = zip(*(features[path] for p in pairs for path in p.images))
        types = (tokens == self.token).int()
        if int(types.sum()) != sum(value.shape[1] for value in values):
            raise ValueError("Mismatched image tokens")
        return dict(input_ids=tokens.pin_memory(), attention_mask=mask.long().pin_memory(),
                    mm_token_type_ids=types.pin_memory(), image_grid_thw=torch.tensor(grids, pin_memory=True),
                    **self.pack_features(values))

    def pack_features(self, values: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        shape = (4, sum(value.shape[1] for value in values), values[0].shape[2])
        flat = torch.empty(shape, dtype=values[0].dtype, pin_memory=True)
        torch.cat(values, dim=1, out=flat)
        return {"features": flat}

    @staticmethod
    def transfer(staged: dict[str, torch.Tensor]) -> dict[str, Any]:
        batch = {name: tensor.cuda(non_blocking=True) for name, tensor in staged.items()}
        layers = batch.pop("features").unbind()
        vision = SimpleNamespace(pooler_output=(layers[0],), deepstack_features=[(v,) for v in layers[1:]])
        return dict(**batch, mm_encoder_outputs={"image": vision})

    def logits(self, batch: dict[str, Any]) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model(**batch, use_cache=False).last_hidden_state[:, -1]
        return hidden.float() @ self.weight

    @torch.no_grad()
    def verify(self, pair: Pair, features: dict[str, Any]) -> None:
        training = self.model.training
        self.model.eval()
        try:
            standard, cached = self.standard([pair]), self.transfer(self.stage([pair], features))
            a, b = self.logits(standard), self.logits(cached)
            passed = torch.allclose(a, b, atol=self.cfg["cache_atol"], rtol=self.cfg["cache_rtol"])
            for name in self.parity_fields:
                passed &= torch.equal(standard[name], cached[name])
            refs = len(pair.images) - 1
            self.cache_by_refs[refs] = passed
            print("Vision parity", refs, a.item(), b.item(), passed, flush=True)
        finally:
            self.model.train(training)
            self.model.visual.eval()

    def score(self, pairs: list[Pair], cache: Cache, budget: int, limit: int
              ) -> Iterator[tuple[list[Pair], torch.Tensor, int, int]]:
        # Features are shared by image. Only parity depends on the number of references.
        eligible = [p for p in pairs if self.cache_by_refs.get(len(p.images) - 1, True)]
        features = self.features(eligible, cache) if eligible else {}
        for pair in eligible:
            if len(pair.images) - 1 not in self.cache_by_refs:
                self.verify(pair, features)
        cached, direct = [], []
        for pair in pairs:
            (cached if self.cache_by_refs[len(pair.images) - 1] else direct).append(pair)
        if cached:
            yield from self._score_group(cached, features, budget, limit)
        if direct:
            yield from self._score_group(direct, None, budget, limit)

    def _score_group(self, pairs: list[Pair], features: dict[str, Any] | None, budget: int, limit: int
                     ) -> Iterator[tuple[list[Pair], torch.Tensor, int, int]]:
        lengths = ([len(self.expand(p, features)) for p in pairs] if features is not None
                   else self.direct_lengths(pairs))
        groups = list(self.partition(pairs, lengths, budget, limit))
        chunks = [[pairs[i] for i in indices] for indices in groups]
        if features is not None:
            inputs = self.prepared(chunks, lambda chunk: self.stage(chunk, features), ahead=True)
        else:
            inputs = self.prepared(chunks, self.prepare_images, self.cfg.get("prefetch_images", False))
        for indices, chunk, ready in zip(groups, chunks, inputs, strict=True):
            batch = self.transfer(ready) if features is not None else ready.to("cuda")
            yield chunk, self.logits(batch), sum(lengths[i] for i in indices), batch["input_ids"].numel()
            del batch

    def direct_lengths(self, pairs: list[Pair]) -> list[int]:
        return [len(self.prompt(p)[1]) + len(p.images) * (self.r.max_pixels // 1024 - 1) for p in pairs]

    def partition(self, pairs: list[Pair], lengths: list[int], budget: int, limit: int) -> Iterator[list[int]]:
        return batches(lengths, budget, limit)
