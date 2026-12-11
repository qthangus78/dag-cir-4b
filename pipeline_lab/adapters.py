"""Strict, revision-pinned experimental encoders. No fallback or trained head."""
from __future__ import annotations

from typing import Any
import time

import numpy as np
from PIL import Image

from src.models.backbones import BGEVLLargeBackbone, l2_normalize
from pipeline_lab.assets import resolve_snapshot


class Encoder:
    def __init__(self, kind: str, spec: dict[str, Any], dtype: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer

        self.kind = kind
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        # Exact snapshots also pin remote model/processor code.
        self.path = resolve_snapshot(spec)
        if kind == "bge":
            self.bge = BGEVLLargeBackbone(self.path, device=self.device, dtype=dtype)
            self.model = self.bge.torch_module
        else:
            self.model = AutoModel.from_pretrained(
                self.path, trust_remote_code=True, dtype=self.dtype
            ).eval().to(self.device)
            if kind == "clipstral":
                self.processor = AutoImageProcessor.from_pretrained(self.path, trust_remote_code=True)
                self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
            elif kind == "siglip2":
                self.processor = AutoProcessor.from_pretrained(self.path)
            else:
                raise ValueError(f"Unsupported encoder: {kind}")

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        # Transformers versions may return a ModelOutput from get_*_features.
        if not hasattr(value, "detach"):
            value = value.pooler_output
        result = value.detach().float().cpu().numpy()
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError("Invalid model embeddings")
        return l2_normalize(result).astype(np.float32)

    def images(self, paths: list[str], batch_size: int, *, progress: bool = True) -> np.ndarray:
        import torch

        if self.kind == "bge":
            from pipeline_lab.progress import show_progress
            started = time.perf_counter()
            return self.bge.encode_images(paths, batch_size=batch_size,
                progress_callback=lambda done, total: show_progress('gallery', done, total, started,
                    'unique_gallery_images', batch_size=batch_size))
        from pipeline_lab.progress import show_progress
        chunks = []
        started = time.perf_counter()
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            with torch.inference_mode():
                if self.kind == "clipstral":
                    pixels = [p.to(device=self.device, dtype=self.dtype)
                              for p in self.processor(images)["pixel_values"]]
                    value = self.model.get_image_features(pixels)
                else:
                    inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                    inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
                    value = self.model.get_image_features(**inputs)
                chunks.append(self._numpy(value))
            if progress:
                show_progress('gallery', min(start + batch_size, len(paths)), len(paths), started,
                              'unique_gallery_images', batch_size=len(images))
        return np.concatenate(chunks)

    def query(self, paths: list[str], text: str, text_weight: float) -> np.ndarray:
        import torch

        if self.kind == "bge":
            return l2_normalize(self.bge.encode_native_composed(paths, [text] * len(paths)).mean(0))
        images = self.images(paths, 1, progress=False).mean(0)
        with torch.inference_mode():
            if self.kind == "clipstral":
                tokens = self.tokenizer([text], padding=True, return_tensors="pt").to(self.device)
                value = self.model.get_text_features(tokens.input_ids, tokens.attention_mask)
            else:
                tokens = self.processor(text=[text], padding="max_length", truncation=True,
                                        return_tensors="pt").to(self.device)
                value = self.model.get_text_features(**tokens)
            words = self._numpy(value)[0]
        return l2_normalize((1 - text_weight) * l2_normalize(images) + text_weight * words)
