"""Contribution #1: Difference-Aware Gated Multi-Image Combiner (DAG-CIR Head).

Addresses two major failure modes documented in PinPoint (Mahadev et al., 2026):
1. Multi-Image Queries (13.4% of PinPoint): Uses text-conditioned scaled dot-product
   attention over N >= 1 reference image embeddings instead of naive averaging.
2. Explicit Hard Negatives & Reference Clones (32.8 negatives/query): Applies
   Difference-Aware Gated Fusion + Orthogonal Reference Repulsion, subtracting the
   component of the reference image orthogonal to the modification direction when
   swap/removal instructions are present.

The head is a residual on top of the backbone's own composed query
(BGE-VL: normalize(raw_text + raw_image), one per reference image). The final
query is

    q = normalize(w * native_agg + (1 - w) * head(refs, text))

where `native_agg` is the per-reference native composed vectors pooled with the
head's attention weights. Training (`scripts/train_dag_head.py`) optimizes this
exact expression, so train and inference see the same function.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from src.models.backbones import l2_normalize


def estimate_dag_head_params(embed_dim: int = 768, hidden_dim: int = 1024) -> int:
    """Exact parameter count of DAGCIRTorchModule for budget auditing."""
    # Query/Key/Value projections (3 * D * D) + Gate MLP (4D -> H -> 2D) + Delta MLP (4D -> H -> D) + LayerNorms
    qkv = 3 * (embed_dim * embed_dim + embed_dim)
    gate_mlp = (4 * embed_dim * hidden_dim + hidden_dim) + (
        hidden_dim * (2 * embed_dim) + 2 * embed_dim
    )
    delta_mlp = (4 * embed_dim * hidden_dim + hidden_dim) + (
        hidden_dim * embed_dim + embed_dim
    )
    norms = 4 * embed_dim
    return int(qkv + gate_mlp + delta_mlp + norms)


def build_pytorch_dag_head(
    embed_dim: int = 768, hidden_dim: int = 1024, dropout: float = 0.1
) -> Any:
    """Constructs the trainable PyTorch `nn.Module` when PyTorch is installed."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DAGCIRTorchModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.w_q = nn.Linear(embed_dim, embed_dim)
            self.w_k = nn.Linear(embed_dim, embed_dim)
            self.w_v = nn.Linear(embed_dim, embed_dim)

            self.gate_mlp = nn.Sequential(
                nn.Linear(4 * embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2 * embed_dim),
            )
            self.delta_mlp = nn.Sequential(
                nn.Linear(4 * embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
            )
            self.ln_v = nn.LayerNorm(embed_dim)
            self.ln_t = nn.LayerNorm(embed_dim)

        def aggregate_multi_refs(
            self,
            ref_embs: torch.Tensor,
            text_emb: torch.Tensor,
            ref_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """ref_embs: [B, M, D], text_emb: [B, D], ref_mask: [B, M] bool (True = real).

            Returns v_agg: [B, D] and attn: [B, M] (padded slots get weight 0).
            """
            q = self.w_q(text_emb).unsqueeze(1)  # [B, 1, D]
            k = self.w_k(ref_embs)               # [B, M, D]
            v = self.w_v(ref_embs)               # [B, M, D]
            scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) / math.sqrt(self.embed_dim)
            if ref_mask is not None:
                scores = scores.masked_fill(~ref_mask, float("-inf"))
                mask_f = ref_mask.unsqueeze(-1).to(ref_embs.dtype)
                ref_mean = (ref_embs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            else:
                ref_mean = ref_embs.mean(dim=1)
            attn = torch.softmax(scores, dim=-1)  # [B, M]
            # Residual blend with the mean reference representation for stability
            v_att = torch.matmul(attn.unsqueeze(1), v).squeeze(1)
            v_agg = F.normalize(0.5 * ref_mean + 0.5 * v_att, dim=-1)
            return v_agg, attn

        def forward(
            self,
            ref_embs: torch.Tensor,
            text_emb: torch.Tensor,
            ortho_beta: float | torch.Tensor = 0.22,
            ref_mask: torch.Tensor | None = None,
            return_attn: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if ref_embs.dim() == 2:
                ref_embs = ref_embs.unsqueeze(1)
            v_agg, attn = self.aggregate_multi_refs(ref_embs, text_emb, ref_mask)
            v_norm = self.ln_v(v_agg)
            t_norm = self.ln_t(text_emb)

            joint = torch.cat([v_norm, t_norm, v_norm * t_norm, t_norm - v_norm], dim=-1)
            gates = torch.sigmoid(self.gate_mlp(joint))
            g_v, g_t = gates.chunk(2, dim=-1)
            delta = self.delta_mlp(joint)

            composed = g_v * v_agg + g_t * text_emb + 0.35 * delta

            t_unit = F.normalize(text_emb, dim=-1)
            proj_on_t = (v_agg * t_unit).sum(dim=-1, keepdim=True) * t_unit
            v_ortho = v_agg - proj_on_t
            if isinstance(ortho_beta, torch.Tensor):
                composed = composed - ortho_beta.view(-1, 1) * v_ortho
            elif ortho_beta > 0.0:
                composed = composed - ortho_beta * v_ortho

            out = F.normalize(composed, dim=-1)
            if return_attn:
                return out, attn, v_agg
            return out

    return DAGCIRTorchModule()


def effective_ortho_beta(base: float, is_swap_or_remove: bool, has_negation: bool) -> float:
    """Per-query repulsion strength; shared by inference and training."""
    beta = base
    if is_swap_or_remove:
        beta = min(0.42, beta * 1.45)
    if has_negation:
        beta = min(0.48, beta + 0.08)
    return beta


def blend_with_native_torch(
    head_q: Any, native: Any, attn: Any, weight: float
) -> Any:
    """Torch twin of `DAGCIRCombiner._blend_with_native` (used by training).

    head_q: [B, D], native: [B, M, D] per-reference native composed vectors,
    attn: [B, M] attention weights (0 on padded slots).
    """
    import torch
    import torch.nn.functional as F

    if weight <= 0.0:
        return head_q
    native_agg = F.normalize(torch.matmul(attn.unsqueeze(1), native).squeeze(1), dim=-1)
    return F.normalize(weight * native_agg + (1.0 - weight) * head_q, dim=-1)


class DAGCIRCombiner:
    """Unified DAG-CIR Combiner supporting trained PyTorch checkpoints & NumPy inference."""

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 1024,
        ortho_repulsion_beta: float = 0.22,
        checkpoint_path: str | None = None,
        device: str = "cuda",
        enabled: bool = True,
        native_blend_weight: float = 0.55,
        expected_backbone: str | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.ortho_repulsion_beta = ortho_repulsion_beta
        self.enabled = enabled
        self.native_blend_weight = float(native_blend_weight)
        self.declared_params = estimate_dag_head_params(embed_dim, hidden_dim)
        self.license_name = "MIT"
        self.model_name = "DAG-CIR-MultiRef-Head"
        self.torch_module: Any = None
        self.device = "cpu"
        self._has_trained_weights = False
        self.training_config: dict[str, str] | None = None

        if enabled and checkpoint_path and Path(checkpoint_path).exists():
            try:
                import torch

                self.device = (
                    device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
                )
                state = torch.load(checkpoint_path, map_location=self.device)
                meta = state if isinstance(state, dict) else {}
                trained_on = meta.get("backbone_model")
                # Checkpoints without metadata predate the train/inference-consistent
                # recipe (ADR 0003) and are rejected, so they surface as a fallback.
                if expected_backbone and trained_on != expected_backbone:
                    raise ValueError(
                        f"checkpoint was trained on backbone '{trained_on}', "
                        f"pipeline runs '{expected_backbone}' (retrain the head)"
                    )
                for key, want in (("embed_dim", embed_dim), ("hidden_dim", hidden_dim)):
                    if key in meta and int(meta[key]) != int(want):
                        raise ValueError(f"checkpoint {key}={meta[key]} != configured {want}")
                mod = build_pytorch_dag_head(embed_dim=embed_dim, hidden_dim=hidden_dim)
                mod.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                mod.eval().to(self.device)
                self.torch_module = mod
                self._has_trained_weights = True
                self.training_config = meta.get("training_config")
                if "native_blend_weight" in state:
                    self.native_blend_weight = float(state["native_blend_weight"])
            except Exception as exc:
                print(f"[DAG-CIR] Could not load checkpoint {checkpoint_path}: {exc}")

    @property
    def has_trained_weights(self) -> bool:
        return self._has_trained_weights

    def _effective_beta(self, is_swap_or_remove: bool, has_negation: bool) -> float:
        return effective_ortho_beta(self.ortho_repulsion_beta, is_swap_or_remove, has_negation)

    def _blend_with_native(
        self, q_vec: np.ndarray, native_vecs: np.ndarray | None, attn: np.ndarray
    ) -> np.ndarray:
        if native_vecs is None or self.native_blend_weight <= 0.0:
            return q_vec
        native_agg = l2_normalize((attn @ native_vecs)[None, :])[0]
        w = self.native_blend_weight
        return l2_normalize((w * native_agg + (1.0 - w) * q_vec)[None, :])[0]

    def compose_single(
        self,
        ref_vecs: np.ndarray,
        text_vec: np.ndarray,
        is_swap_or_remove: bool = False,
        has_negation: bool = False,
        native_composed_vecs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Composes [M, D] refs + [D] text (+ optional [M, D] native) -> ([D] query, [M] attn)."""
        if ref_vecs.ndim == 1:
            ref_vecs = ref_vecs[None, :]
        text_vec = l2_normalize(text_vec.reshape(1, -1))[0]
        ref_vecs = l2_normalize(ref_vecs, axis=-1)
        if native_composed_vecs is not None:
            native_composed_vecs = l2_normalize(
                native_composed_vecs.reshape(ref_vecs.shape[0], -1), axis=-1
            )

        if not self.enabled:
            # Ablation baseline: the backbone's own composed query, averaged over refs.
            attn = np.full(ref_vecs.shape[0], 1.0 / ref_vecs.shape[0], dtype=np.float32)
            if native_composed_vecs is not None:
                q_vec = l2_normalize(native_composed_vecs.mean(axis=0)[None, :])[0]
            else:
                q_vec = l2_normalize((ref_vecs.mean(axis=0) + text_vec)[None, :])[0]
            return q_vec.astype(np.float32), attn

        beta = self._effective_beta(is_swap_or_remove, has_negation)

        if self._has_trained_weights and self.torch_module is not None:
            import torch

            with torch.inference_mode():
                r_t = torch.from_numpy(ref_vecs).unsqueeze(0).to(self.device)
                t_t = torch.from_numpy(text_vec).unsqueeze(0).to(self.device)
                out_t, attn_t, _ = self.torch_module(
                    r_t, t_t, ortho_beta=beta, return_attn=True
                )
                q_vec = out_t.squeeze(0).float().cpu().numpy()
                attn = attn_t.squeeze(0).float().cpu().numpy()
        else:
            # Analytic training-free DAG-CIR composition:
            # 1. Text-conditioned multi-reference attention
            logits = (ref_vecs @ text_vec) / math.sqrt(max(1.0, float(self.embed_dim) / 64.0))
            logits = logits - np.max(logits)
            attn = np.exp(logits) / np.sum(np.exp(logits))
            v_agg = l2_normalize((0.5 * np.mean(ref_vecs, axis=0) + 0.5 * (attn @ ref_vecs))[None, :])[0]

            # 2. Adaptive gating between visual anchor & textual modification
            alignment = float(np.clip(np.dot(v_agg, text_vec), -1.0, 1.0))
            # Lower visual weight & stronger text weight when swapping/negating
            w_text = 0.64 + (0.10 if is_swap_or_remove else 0.0)
            w_vis = (1.0 - w_text) + 0.08 * max(0.0, alignment)
            composed = w_vis * v_agg + w_text * text_vec

            # 3. Orthogonal reference repulsion (prevents returning unchanged reference clones)
            if beta > 0.0:
                proj_on_t = float(np.dot(v_agg, text_vec)) * text_vec
                v_ortho = v_agg - proj_on_t
                composed = composed - beta * v_ortho

            q_vec = l2_normalize(composed[None, :])[0]

        q_vec = self._blend_with_native(q_vec, native_composed_vecs, attn)
        return q_vec.astype(np.float32), attn.astype(np.float32)
