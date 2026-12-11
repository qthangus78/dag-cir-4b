"""Experimental zero-initialized residual around the existing DAG-CIR head."""
from __future__ import annotations

from typing import Any

from src.models.dag_cir_head import build_pytorch_dag_head, estimate_dag_head_params


def estimate_native_residual_params(embed_dim: int, hidden_dim: int) -> int:
    return estimate_dag_head_params(embed_dim, hidden_dim) + embed_dim * embed_dim


def build_native_residual_dag(embed_dim: int, hidden_dim: int, dropout: float,
                              residual_scale: float) -> Any:
    """At initialization, exactly reproduce normalize(raw_image + raw_text)."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class NativeResidualDAG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dag = build_pytorch_dag_head(embed_dim, hidden_dim, dropout)
            self.residual = nn.Linear(embed_dim, embed_dim, bias=False)
            nn.init.zeros_(self.residual.weight)

        def forward(self, refs: Any, text: Any, native_raw: Any, beta: Any) -> Any:
            delta = self.residual(self.dag(refs, text, ortho_beta=beta))
            magnitude = torch.linalg.vector_norm(native_raw, dim=-1, keepdim=True)
            return F.normalize(native_raw + residual_scale * magnitude * delta, dim=-1)

    return NativeResidualDAG()
