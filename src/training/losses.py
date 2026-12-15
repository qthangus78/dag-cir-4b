"""Hard-Negative InfoNCE + Margin + Reference-Clone Repulsion Loss (PyTorch).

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
    hard_neg_mask: Any | None = None,
    target_ids: Any | None = None,
    temperature: float = 0.05,
    hn_margin: float = 0.12,
    clone_margin: float = 0.10,
    hn_weight: float = 0.5,
    clone_weight: float = 0.25,
    known_positive_ids: Any | None = None,
    clone_mask: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Computes the CIR training loss.

    Args:
        composed_q:    [B, D] L2-normalized composed query embeddings
        target_pos:    [B, D] L2-normalized positive target image embeddings
        ref_agg:       [B, D] L2-normalized aggregated reference embeddings
        hard_negs:     optional [B, H, D] L2-normalized explicit group hard negatives
        hard_neg_mask: optional [B, H] bool, True for real (non-padded) negatives
        target_ids:    optional [B] long, image index of each target. Other rows
                       sharing the same target are masked out of the in-batch
                       negatives (CIRR reuses targets, so they are false negatives).
        known_positive_ids: optional [B, P] long, all annotated positive image
                            indices per query, padded with -1.
        clone_mask:    optional [B] bool, True when the query has a non-positive reference.
    """
    import torch
    import torch.nn.functional as F

    batch = composed_q.size(0)
    device = composed_q.device

    # 1. In-batch InfoNCE (query -> target), hard negatives added to the denominator
    logits = torch.matmul(composed_q, target_pos.T) / temperature  # [B, B]
    if target_ids is not None:
        positives = target_ids.unsqueeze(1) if known_positive_ids is None else known_positive_ids
        same_target = (positives.unsqueeze(2) == target_ids.reshape(1, 1, -1)).any(dim=1)
        off_diag = ~torch.eye(batch, dtype=torch.bool, device=device)
        logits = logits.masked_fill(same_target & off_diag, float("-inf"))

    neg_sims = None
    if hard_negs is not None and hard_negs.numel() > 0:
        neg_sims = torch.bmm(hard_negs, composed_q.unsqueeze(-1)).squeeze(-1)  # [B, H]
        hn_logits = neg_sims / temperature
        if hard_neg_mask is not None:
            hn_logits = hn_logits.masked_fill(~hard_neg_mask, float("-inf"))
        logits = torch.cat([logits, hn_logits], dim=1)

    labels = torch.arange(batch, device=device)
    loss_infonce = F.cross_entropy(logits, labels)

    # 2. Explicit group hard-negative margin: cos(q, pos) >= cos(q, neg) + margin
    pos_sim = (composed_q * target_pos).sum(dim=-1, keepdim=True)  # [B, 1]
    loss_hn = torch.zeros((), device=device)
    if neg_sims is not None:
        violation = F.relu(neg_sims - pos_sim + hn_margin)
        if hard_neg_mask is not None:
            mask_f = hard_neg_mask.to(violation.dtype)
            loss_hn = (violation * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        else:
            loss_hn = violation.mean()

    # 3. Anti-clone reference repulsion: cos(q, pos) >= cos(q, ref) + clone_margin
    ref_sim = (composed_q * ref_agg).sum(dim=-1, keepdim=True)
    clone_violations = F.relu(ref_sim - pos_sim + clone_margin).squeeze(1)
    if clone_mask is None:
        loss_clone = clone_violations.mean()
    else:
        loss_clone = (clone_violations * clone_mask).sum() / clone_mask.sum().clamp_min(1)

    total = loss_infonce + hn_weight * loss_hn + clone_weight * loss_clone
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_infonce": float(loss_infonce.detach().item()),
        "loss_hard_neg": float(loss_hn.detach().item()),
        "loss_clone_repulsion": float(loss_clone.detach().item()),
    }
    return total, stats
