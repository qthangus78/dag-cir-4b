"""Hard-Negative Margin InfoNCE + Reference-Clone Repulsion Loss (PyTorch).

Designed specifically to leverage CIRR's `img_set` group members as explicit
hard negatives during training so the model generalizes zero-shot to PinPoint's
32.8 explicit hard negatives per query (WITHOUT ever touching PinPoint!).
"""

from __future__ import annotations

from typing import Any


def compute_hard_negative_cir_loss(
    composed_q: Any,
    target_pos: Any,
    ref_agg: Any,
    hard_negs: Any | None = None,
    temperature: float = 0.05,
    hn_margin: float = 0.12,
    clone_margin: float = 0.10,
    hn_weight: float = 0.5,
    clone_weight: float = 0.25,
) -> tuple[Any, dict[str, float]]:
    """Computes total CIR training loss with in-batch InfoNCE + hard-negative margin.

    Args:
        composed_q: [B, D] L2-normalized composed query embeddings
        target_pos: [B, D] L2-normalized positive target image embeddings
        ref_agg:    [B, D] L2-normalized aggregated reference embeddings
        hard_negs:  Optional [B, H, D] L2-normalized explicit group hard negatives
    """
    import torch
    import torch.nn.functional as F

    # 1. Symmetric In-Batch InfoNCE Loss
    logits = torch.matmul(composed_q, target_pos.T) / temperature
    labels = torch.arange(composed_q.size(0), device=composed_q.device)
    loss_infonce = F.cross_entropy(logits, labels)

    # 2. Explicit Group Hard-Negative Margin Loss:
    # Enforce cos(q, pos) >= cos(q, neg_h) + hn_margin for every group distractor!
    pos_sim = (composed_q * target_pos).sum(dim=-1, keepdim=True)  # [B, 1]
    loss_hn = torch.tensor(0.0, device=composed_q.device)
    if hard_negs is not None and hard_negs.numel() > 0:
        neg_sims = torch.bmm(hard_negs, composed_q.unsqueeze(-1)).squeeze(-1)  # [B, H]
        loss_hn = F.relu(neg_sims - pos_sim + hn_margin).mean()

    # 3. Anti-Clone Reference Repulsion Loss:
    # Enforce cos(q, pos) >= cos(q, ref) + clone_margin so model moves away from ref!
    ref_sim = (composed_q * ref_agg).sum(dim=-1, keepdim=True)
    loss_clone = F.relu(ref_sim - pos_sim + clone_margin).mean()

    total = loss_infonce + hn_weight * loss_hn + clone_weight * loss_clone
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_infonce": float(loss_infonce.detach().item()),
        "loss_hard_neg": float(loss_hn.detach().item()),
        "loss_clone_repulsion": float(loss_clone.detach().item()),
    }
    return total, stats
