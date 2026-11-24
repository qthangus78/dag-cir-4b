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
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def l2_normalize(vecs: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=axis, keepdims=True)
    return vecs / np.maximum(norms, eps)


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
    """HuggingFace wrapper for BAAI/bge-vl-large (MMRet-CLIP-L, ~0.428B, MIT)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-vl-large",
        device: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        import torch
        from transformers import AutoModel

        self.model_name = model_name
        self.license_name = "MIT"
        self.declared_params = 428_000_000
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        torch_dtype = (
            torch.bfloat16
            if (dtype == "bfloat16" and self.device == "cuda")
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        self.model.set_processor(model_name)
        self.model.eval().to(self.device)
        self.torch_module = self.model
        self.embed_dim = 768

    def encode_images(self, image_paths: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(image_paths), batch_size):
                batch = image_paths[i : i + batch_size]
                emb = self.model.encode(images=batch)
                outputs.append(emb.detach().float().cpu().numpy())
        return l2_normalize(np.concatenate(outputs, axis=0)).astype(np.float32)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                emb = self.model.encode(text=batch)
                outputs.append(emb.detach().float().cpu().numpy())
        return l2_normalize(np.concatenate(outputs, axis=0)).astype(np.float32)

    def encode_native_composed(
        self, image_paths: list[str], texts: list[str], batch_size: int = 32
    ) -> np.ndarray | None:
        import torch

        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(image_paths), batch_size):
                b_img = image_paths[i : i + batch_size]
                b_txt = texts[i : i + batch_size]
                emb = self.model.encode(images=b_img, text=b_txt)
                outputs.append(emb.detach().float().cpu().numpy())
        return l2_normalize(np.concatenate(outputs, axis=0)).astype(np.float32)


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
    name = str(cfg.get("backbone_name", "BAAI/bge-vl-large"))
    embed_dim = int(cfg.get("embed_dim", 768))
    if name == "lightweight_local":
        return LightweightLocalVisualTextBackbone(embed_dim=embed_dim)

    try:
        return BGEVLLargeBackbone(
            model_name=name,
            device=str(cfg.get("device", "cuda")),
            dtype=str(cfg.get("dtype", "bfloat16")),
        )
    except Exception as exc:
        if not allow_fallback:
            raise
        print(
            f"[Backbone] '{name}' unavailable locally ({exc.__class__.__name__}: {exc}). "
            f"Using 'lightweight_local' visual-semantic encoder for local verification."
        )
        return LightweightLocalVisualTextBackbone(embed_dim=embed_dim)
