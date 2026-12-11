"""Multimodal Vision-Language Backbones for Stage-1 Composed Retrieval.

Supports:
1. `BAAI/bge-vl-large` (~0.428B params, MIT License — MMRet-CLIP-L in PinPoint).
2. `google/siglip2-so400m-patch14-384` / OpenCLIP models (~0.4B-0.88B, Apache-2.0).
3. `lightweight_local` — Deterministic PIL+NumPy Color/Texture/Edge + Semantic
   Attribute encoder so tests & the Web Studio Demo work out-of-the-box on any CPU
   even before downloading multi-GB HuggingFace checkpoints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


def l2_normalize(vecs: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=axis, keepdims=True)
    return vecs / np.maximum(norms, eps)


def _restore_checkpoint_weights(model: Any, model_name: str) -> int:
    """Copies every checkpoint tensor back into `model`; returns how many were wrong.

    Under transformers >= 5 the BGE-VL remote code's legacy `_init_weights` runs
    AFTER loading and re-randomizes `text_model.embeddings.token_embedding` and
    `position_embedding` (found by comparing state_dict to model.safetensors).
    The text tower is then random and differs per process (stage-1 cosine moved
    by ~0.05 between two runs). Restoring from the file is exact on any version.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    local = Path(model_name)
    weights = (
        local / "model.safetensors"
        if local.is_dir()
        else Path(hf_hub_download(model_name, "model.safetensors"))
    )
    ckpt = load_file(str(weights))
    state = model.state_dict()
    unknown = [k for k in ckpt if k not in state]
    if unknown:
        raise RuntimeError(f"Checkpoint tensors not in the model: {unknown[:5]}")
    fixed = 0
    with torch.no_grad():
        for key, value in ckpt.items():
            target = state[key]
            value = value.to(dtype=target.dtype, device=target.device)
            if not torch.equal(target, value):
                target.copy_(value)
                fixed += 1
    return fixed


def _rebuild_position_ids(model: Any) -> int:
    """Re-creates CLIP's non-persistent `position_ids` buffers.

    The BGE-VL remote code registers `position_ids` with `persistent=False`, so
    the checkpoint does not contain it. transformers >= 5 builds models on the
    meta device and does not re-run that `__init__` code, leaving the buffer
    uninitialized (garbage indices -> CUDA device-side assert in
    `position_embedding`). Rebuilding it is a no-op on older transformers.
    """
    import torch

    rebuilt = 0
    for module in model.modules():
        emb = getattr(module, "position_embedding", None)
        if emb is not None and "position_ids" in getattr(module, "_buffers", {}):
            module.position_ids = torch.arange(
                emb.num_embeddings, device=emb.weight.device
            ).expand((1, -1))
            rebuilt += 1
    return rebuilt


class BaseMultimodalBackbone(ABC):
    """Unified interface for encoding gallery images, reference images, and text."""

    model_name: str
    license_name: str
    declared_params: int
    embed_dim: int
    torch_module: Any = None
    # True when this is a stand-in for a real open-weight model (never for submissions).
    is_fallback: bool = False

    @abstractmethod
    def encode_images(self, image_paths: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode image paths into L2-normalized [N, D] float32 embeddings."""

    @abstractmethod
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode modification texts into L2-normalized [N, D] float32 embeddings."""

    def encode_native_composed(
        self, image_paths: list[str], texts: list[str], batch_size: int = 32
    ) -> np.ndarray | None:
        """Optional native multimodal joint encoding (supported by BGE-VL)."""
        return None


class BGEVLLargeBackbone(BaseMultimodalBackbone):
    """HuggingFace wrapper for BAAI/BGE-VL-large (MMRet-CLIP-L, ViT-L/14, ~0.428B, MIT).

    The remote code's `model.encode` tokenizes text without truncation, so any
    query longer than CLIP's 77-token window crashes. This wrapper calls the
    processor and the projection heads directly instead, with truncation, and
    reproduces the model's own composed-query fusion exactly:
        q = normalize(text_features + image_features)   (both un-normalized)
    The raw (un-normalized) features are also exposed so training can cache
    them once and rebuild composed queries without re-running the towers.
    """

    def __init__(
        self,
        model_name: str = "BAAI/BGE-VL-large",
        device: str = "cuda",
        dtype: str = "bfloat16",
        text_max_length: int = 77,
        image_workers: int | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        self.model_name = model_name
        self.license_name = "MIT"
        self.declared_params = 428_000_000
        self.text_max_length = int(text_max_length)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._torch_dtype = (
            torch.bfloat16
            if (dtype == "bfloat16" and self.device == "cuda")
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self._torch_dtype,
        )
        self.restored_tensors = _restore_checkpoint_weights(self.model, model_name)
        if self.restored_tensors:
            print(
                f"[Backbone] Restored {self.restored_tensors} tensors that the remote code "
                f"re-initialized after loading (transformers {__import__('transformers').__version__})."
            )
        _rebuild_position_ids(self.model)
        self.model.set_processor(model_name)
        self.model.eval().to(self.device)
        self.processor = self.model.processor
        self.torch_module = self.model
        workers = int(image_workers) if image_workers else min(8, os.cpu_count() or 1)
        self._workers = ThreadPoolExecutor(max_workers=max(1, workers))
        self._prefetch = ThreadPoolExecutor(max_workers=1)
        self.embed_dim = int(getattr(self.model.config, "projection_dim", 768))

    # ---- image loading (CPU) ----------------------------------------------------
    def _load_one(self, path: str) -> Any:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        return self.processor(images=rgb, return_tensors="pt")["pixel_values"][0]

    def _load_pixels(self, image_paths: list[str]) -> Any:
        """Decode + preprocess a batch on the worker threads -> [B, 3, H, W] (CPU)."""
        import torch

        return torch.stack(list(self._workers.map(self._load_one, image_paths)))

    # ---- raw (un-normalized) projected features --------------------------------
    def _raw_image_features(self, pixel_values: Any) -> Any:
        pixel_values = pixel_values.to(self.device, dtype=self._torch_dtype)
        return self.model.get_image_features(pixel_values)

    def _raw_image_batch(self, image_paths: list[str]) -> Any:
        return self._raw_image_features(self._load_pixels(image_paths))

    def _raw_text_batch(self, texts: list[str]) -> Any:
        tok = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.text_max_length,
        ).to(self.device)
        return self.model.get_text_features(**tok)

    def encode_images_raw(self, image_paths: list[str], batch_size: int = 64,
                          progress_callback: Callable[[int, int], None] | None = None) -> np.ndarray:
        """JPEG decoding is the bottleneck (measured ~38 img/s on one thread vs
        ~74 img/s for the GPU forward), so batches are decoded on `image_workers`
        threads and the next batch is prefetched while the GPU runs the current one."""
        import torch

        batches = [image_paths[i : i + batch_size] for i in range(0, len(image_paths), batch_size)]
        if not batches:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        outputs: list[np.ndarray] = []
        pending = self._prefetch.submit(self._load_pixels, batches[0])
        with torch.inference_mode():
            for bi in range(len(batches)):
                pixels = pending.result()
                if bi + 1 < len(batches):
                    pending = self._prefetch.submit(self._load_pixels, batches[bi + 1])
                outputs.append(self._raw_image_features(pixels).float().cpu().numpy())
                if progress_callback is not None:
                    progress_callback(min((bi + 1) * batch_size, len(image_paths)), len(image_paths))
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def encode_texts_raw(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                emb = self._raw_text_batch(texts[i : i + batch_size])
                outputs.append(emb.float().cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32)

    # ---- public normalized API ---------------------------------------------------
    def encode_images(self, image_paths: list[str], batch_size: int = 64,
                      progress_callback: Callable[[int, int], None] | None = None) -> np.ndarray:
        return l2_normalize(self.encode_images_raw(image_paths, batch_size, progress_callback)).astype(np.float32)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return l2_normalize(self.encode_texts_raw(texts, batch_size)).astype(np.float32)

    def encode_native_composed(
        self, image_paths: list[str], texts: list[str], batch_size: int = 32
    ) -> np.ndarray | None:
        """MMRet-CLIP composed query: normalize(raw_text + raw_image), pairwise."""
        if len(image_paths) != len(texts):
            raise ValueError("image_paths and texts must have the same length.")
        raw = self.encode_images_raw(image_paths, batch_size) + self.encode_texts_raw(
            texts, batch_size
        )
        return l2_normalize(raw).astype(np.float32)


class LightweightLocalVisualTextBackbone(BaseMultimodalBackbone):
    """Zero-download visual + semantic attribute encoder for instant CPU testing & demos.

    This is a FALLBACK: it is not the model described in the report and must not
    be used to produce Codabench submissions (REQ CR-06).

    Extracts genuine visual descriptors (RGB/HSV color channels, brightness, contrast,
    horizontal stripe energy, vertical stripe energy, center-vs-border layout) into
    dedicated semantic slots aligned with bilingual (EN/VI) visual modification concepts,
    projected cleanly into `embed_dim` dimensions.
    """

    is_fallback = True

    CONCEPT_SLOTS: dict[int, tuple[str, ...]] = {
        0: ("red", "crimson", "scarlet", "maroon", "đỏ"),
        1: ("green", "emerald", "olive", "mint", "xanh lá"),
        2: ("blue", "navy", "cobalt", "azure", "cyan", "xanh dương", "xanh"),
        3: ("yellow", "gold", "amber", "mustard", "vàng"),
        4: ("black", "dark", "charcoal", "ebony", "đen", "tối"),
        5: ("white", "bright", "ivory", "cream", "snow", "trắng", "sáng"),
        6: ("pink", "rose", "magenta", "hồng"),
        7: ("purple", "violet", "lavender", "tím"),
        8: ("orange", "coral", "rust", "cam"),
        9: ("brown", "beige", "tan", "khaki", "wood", "nâu", "be"),
        10: ("vertical", "vertical stripes", "tall stripes", "sọc dọc", "kẻ dọc"),
        11: ("horizontal", "horizontal stripes", "wide stripes", "sọc ngang", "kẻ ngang"),
        12: ("stripes", "striped", "patterned", "textured", "checkered", "sọc", "họa tiết", "kẻ"),
        13: ("solid", "plain", "minimalist", "smooth", "clean", "trơn", "đơn sắc"),
        14: ("round", "circle", "circular", "tròn"),
        15: ("square", "rectangular", "boxy", "professional", "formal", "vuông", "công sở"),
    }

    def __init__(self, embed_dim: int = 768, seed: int = 42) -> None:
        self.model_name = "lightweight_local_vision_text"
        self.license_name = "MIT"
        self.declared_params = 0
        self.embed_dim = embed_dim
        self.torch_module = None
        rng = np.random.default_rng(seed)
        # Orthonormal basis mapping 32 interpretable visual/semantic slots -> embed_dim
        raw_basis = rng.standard_normal((32, embed_dim)).astype(np.float32)
        q, _ = np.linalg.qr(raw_basis.T)
        self._basis = q.T.astype(np.float32)  # [32, embed_dim]

    def _extract_image_slots(self, image_path: str) -> np.ndarray:
        slots = np.zeros(32, dtype=np.float32)
        p = Path(image_path)
        if not p.exists():
            # Deterministic hash fallback if path is virtual
            digest = hashlib.sha256(image_path.encode("utf-8")).digest()
            arr = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
            slots[: len(arr)] = arr - 0.5
            return slots

        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        saturation = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)

        # Color dominance scores aligned with CONCEPT_SLOTS 0..9
        slots[0] = float(np.mean(np.clip(r - np.maximum(g, b), 0, 1))) * 2.5
        slots[1] = float(np.mean(np.clip(g - np.maximum(r, b), 0, 1))) * 2.5
        slots[2] = float(np.mean(np.clip(b - np.maximum(r, g), 0, 1))) * 2.5
        slots[3] = float(np.mean(np.clip(np.minimum(r, g) - b, 0, 1))) * 2.5
        slots[4] = float(np.mean((luminance < 0.28).astype(np.float32))) * 1.8
        slots[5] = float(np.mean(((luminance > 0.78) & (saturation < 0.18)).astype(np.float32))) * 1.8
        slots[6] = float(np.mean(np.clip(r - g, 0, 1) * np.clip(b - g, 0, 1))) * 3.0
        slots[7] = float(np.mean(np.clip(np.minimum(r, b) - g, 0, 1))) * 2.5
        slots[8] = float(np.mean(np.clip(r - b, 0, 1) * (g > 0.35))) * 2.0
        slots[9] = float(np.mean(((r > g) & (g > b) & (luminance < 0.65)).astype(np.float32))) * 1.4

        # Spatial frequency / stripe directionality (slots 10..13)
        dx = float(np.mean(np.abs(np.diff(luminance, axis=1))))  # Vertical edges -> vertical stripes!
        dy = float(np.mean(np.abs(np.diff(luminance, axis=0))))  # Horizontal edges -> horizontal stripes!
        slots[10] = max(0.0, (dx - dy * 0.6)) * 6.0
        slots[11] = max(0.0, (dy - dx * 0.6)) * 6.0
        slots[12] = (dx + dy) * 3.5
        slots[13] = max(0.0, 1.0 - (dx + dy) * 6.0) * 1.5

        # Center vs border shape cues (slots 14..15)
        center = luminance[16:48, 16:48]
        corners = np.concatenate(
            [
                luminance[:12, :12].ravel(),
                luminance[:12, -12:].ravel(),
                luminance[-12:, :12].ravel(),
                luminance[-12:, -12:].ravel(),
            ]
        )
        fg_contrast = abs(float(np.mean(center)) - float(np.mean(corners)))
        slots[14] = fg_contrast * 1.5
        slots[15] = float(np.std(center)) * 1.5

        # Fine-grained spatial quadrant RGB summary in slots 16..27
        quads = [
            rgb[:32, :32],
            rgb[:32, 32:],
            rgb[32:, :32],
            rgb[32:, 32:],
        ]
        idx = 16
        for q_arr in quads:
            slots[idx : idx + 3] = np.mean(q_arr, axis=(0, 1)) * 0.6
            idx += 3
        return slots

    def _extract_text_slots(self, text: str) -> np.ndarray:
        slots = np.zeros(32, dtype=np.float32)
        lower = f" {text.lower()} "

        for slot_idx, keywords in self.CONCEPT_SLOTS.items():
            for kw in keywords:
                if f" {kw} " in lower or kw in lower:
                    # Check if explicitly negated right before keyword ("without stripes", "no red")
                    negated = any(
                        neg_prefix in lower
                        for neg_prefix in (
                            f"without {kw}",
                            f"no {kw}",
                            f"remove {kw}",
                            f"instead of {kw}",
                            f"rather than {kw}",
                            f"không có {kw}",
                            f"bỏ {kw}",
                        )
                    )
                    slots[slot_idx] += -1.8 if negated else 2.2
                    break

        # Deterministic token n-gram residual in slots 28..31 for lexical specificity
        tokens = [t for t in lower.split() if len(t) > 2]
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            slots[28 + (h % 4)] += 0.25 if (h % 2 == 0) else -0.25
        return slots

    def encode_images(self, image_paths: list[str], batch_size: int = 64) -> np.ndarray:
        slot_mat = np.stack([self._extract_image_slots(p) for p in image_paths], axis=0)
        vecs = slot_mat @ self._basis
        return l2_normalize(vecs).astype(np.float32)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        slot_mat = np.stack([self._extract_text_slots(t) for t in texts], axis=0)
        vecs = slot_mat @ self._basis
        return l2_normalize(vecs).astype(np.float32)


def build_backbone(cfg: dict[str, Any], allow_fallback: bool = True) -> BaseMultimodalBackbone:
    """Factory that loads the configured open-weight backbone or local fallback."""
    name = str(cfg.get("backbone_name", "BAAI/BGE-VL-large"))
    embed_dim = int(cfg.get("embed_dim", 768))
    if name == "lightweight_local":
        return LightweightLocalVisualTextBackbone(embed_dim=embed_dim)

    try:
        if not name.lower().startswith("baai/bge-vl"):
            # Only the MMRet-CLIP wrapper is implemented; never load another
            # checkpoint through it (it relies on `set_processor` + CLIP heads).
            raise NotImplementedError(f"No backbone wrapper implemented for '{name}'.")
        return BGEVLLargeBackbone(
            model_name=str(cfg.get("model_path") or name),
            device=str(cfg.get("device", "cuda")),
            dtype=str(cfg.get("dtype", "bfloat16")),
            text_max_length=int(cfg.get("text_max_length", 77)),
            image_workers=cfg.get("image_loader_workers"),
        )
    except Exception as exc:
        if not allow_fallback:
            raise
        print(
            f"[Backbone] '{name}' unavailable locally ({exc.__class__.__name__}: {exc}). "
            f"Using 'lightweight_local' visual-semantic encoder for local verification."
        )
        return LightweightLocalVisualTextBackbone(embed_dim=embed_dim)
