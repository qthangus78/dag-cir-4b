"""Contribution #1: Difference-Aware Gated Multi-Image Combiner (DAG-CIR Head).

Addresses two major failure modes documented in PinPoint (Mahadev et al., 2026):
1. Multi-Image Queries (13.4% of PinPoint): Uses text-conditioned scaled dot-product
   attention over N >= 1 reference image embeddings instead of naive averaging.
2. Explicit Hard Negatives & Reference Clones (32.8 negatives/query): Applies
   Difference-Aware Gated Fusion + Orthogonal Reference Repulsion, subtracting the
   component of the reference image orthogonal to the modification direction when
   swap/removal instructions are present.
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
            self, ref_embs: torch.Tensor, text_emb: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """ref_embs: [B, M, D], text_emb: [B, D] -> v_agg: [B, D], attn: [B, M]."""
            q = self.w_q(text_emb).unsqueeze(1)  # [B, 1, D]
            k = self.w_k(ref_embs)               # [B, M, D]
            v = self.w_v(ref_embs)               # [B, M, D]
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.embed_dim)
            attn = torch.softmax(scores, dim=-1)  # [B, 1, M]
            # Residual blend with mean reference representation for stability
            v_att = torch.matmul(attn, v).squeeze(1)
            v_agg = F.normalize(0.5 * ref_embs.mean(dim=1) + 0.5 * v_att, dim=-1)
            return v_agg, attn.squeeze(1)

        def forward(
            self,
            ref_embs: torch.Tensor,
            text_emb: torch.Tensor,
            ortho_beta: float = 0.22,
        ) -> torch.Tensor:
            if ref_embs.dim() == 2:
                ref_embs = ref_embs.unsqueeze(1)
            v_agg, _ = self.aggregate_multi_refs(ref_embs, text_emb)
            v_norm = self.ln_v(v_agg)
            t_norm = self.ln_t(text_emb)

            joint = torch.cat([v_norm, t_norm, v_norm * t_norm, t_norm - v_norm], dim=-1)
            gates = torch.sigmoid(self.gate_mlp(joint))
            g_v, g_t = gates.chunk(2, dim=-1)
            delta = self.delta_mlp(joint)

            composed = g_v * v_agg + g_t * text_emb + 0.35 * delta

            if ortho_beta > 0.0:
                t_unit = F.normalize(text_emb, dim=-1)
                proj_on_t = (v_agg * t_unit).sum(dim=-1, keepdim=True) * t_unit
                v_ortho = v_agg - proj_on_t
                composed = composed - ortho_beta * v_ortho

            return F.normalize(composed, dim=-1)

    return DAGCIRTorchModule()


class DAGCIRCombiner:
    """Unified DAG-CIR Combiner supporting trained PyTorch checkpoints & NumPy inference."""

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 1024,
        ortho_repulsion_beta: float = 0.22,
        checkpoint_path: str | None = None,
        device: str = "cuda",
    ) -> None:
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.ortho_repulsion_beta = ortho_repulsion_beta
        self.declared_params = estimate_dag_head_params(embed_dim, hidden_dim)
        self.license_name = "MIT"
        self.model_name = "DAG-CIR-MultiRef-Head"
        self.torch_module: Any = None
        self._has_trained_weights = False

        if checkpoint_path and Path(checkpoint_path).exists():
            try:
                import torch

                self.device = (
                    device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
                )
                mod = build_pytorch_dag_head(embed_dim=embed_dim, hidden_dim=hidden_dim)
                state = torch.load(checkpoint_path, map_location=self.device)
                mod.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                mod.eval().to(self.device)
                self.torch_module = mod
                self._has_trained_weights = True
            except Exception as exc:
                print(f"[DAG-CIR] Could not load checkpoint {checkpoint_path}: {exc}")

    @property
    def has_trained_weights(self) -> bool:
        return self._has_trained_weights

    def compose_single(
        self,
        ref_vecs: np.ndarray,
        text_vec: np.ndarray,
        is_swap_or_remove: bool = False,
        has_negation: bool = False,
        native_composed_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Composes [M, D] reference embeddings + [D] text embedding -> ([D] query, [M] attn)."""
        if ref_vecs.ndim == 1:
            ref_vecs = ref_vecs[None, :]
        text_vec = l2_normalize(text_vec.reshape(1, -1))[0]
        ref_vecs = l2_normalize(ref_vecs, axis=-1)

        beta = self.ortho_repulsion_beta
        if is_swap_or_remove:
            beta = min(0.42, beta * 1.45)
        if has_negation:
            beta = min(0.48, beta + 0.08)

        if self._has_trained_weights and self.torch_module is not None:
            import torch

            with torch.inference_mode():
                r_t = torch.from_numpy(ref_vecs).unsqueeze(0).to(self.device)
                t_t = torch.from_numpy(text_vec).unsqueeze(0).to(self.device)
                _, attn_t = self.torch_module.aggregate_multi_refs(r_t, t_t)
                out_t = self.torch_module(r_t, t_t, ortho_beta=beta)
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

        if native_composed_vec is not None:
            q_vec = l2_normalize((0.55 * native_composed_vec + 0.45 * q_vec)[None, :])[0]

        return q_vec.astype(np.float32), attn.astype(np.float32)
