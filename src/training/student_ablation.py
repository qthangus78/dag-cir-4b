"""Paired student objectives and group-aware validation comparisons."""
from __future__ import annotations

from collections import defaultdict
import json
from typing import Any

import numpy as np

from src.evaluation.metrics import CS419_CUTOFF_WEIGHTS, average_precision_at_k, recall_at_k


def accept_teacher(rows: list[dict], pairs: list[dict], parse: Any) -> dict[str, list[str]]:
    """Only consistent positive outputs; no relabeling, retries or confidence fitting."""
    if len(rows) != len(pairs):
        raise ValueError("Incomplete teacher run")
    accepted: dict[str, list[str]] = defaultdict(list)
    for row, pair in zip(rows, pairs):
        for key in ("query_id", "candidate_id", "reference_ids", "instruction", "known_label"):
            if row[key] != pair[key]:
                raise ValueError("Teacher rows do not match the training inputs")
        try:
            parsed = parse(row["raw"])
            error = None
        except (ValueError, TypeError) as exc:
            parsed, error = {"label": "unknown", "checks": []}, f"{type(exc).__name__}: {exc}"
        if parsed != row["judgment"] or error != row["schema_error"]:
            raise ValueError("Teacher parsed output differs from raw/error")
        if error is None and parsed["label"] == "positive":
            accepted[pair["query_id"]].append(pair["candidate_id"])
    return dict(accepted)


def positive_distribution(queries: list[dict], image_ids: list[str], teacher: dict[str, list[str]],
                          weight: float, device: str) -> Any:
    """Original targets weight 1; auxiliary teacher positives weight <1, per query."""
    import torch
    if not 0 < weight < 1:
        raise ValueError("Teacher weight must be strictly between zero and one")
    index = {iid: i for i, iid in enumerate(image_ids)}
    result = torch.zeros((len(queries), len(image_ids)), device=device)
    for qi, query in enumerate(queries):
        for iid in query["positive_ids"]:
            result[qi, index[iid]] = 1.0
        for iid in teacher.get(query["query_id"], []):
            if iid in query["positive_ids"] or iid in query["reference_ids"]:
                raise ValueError("Teacher must not replace original annotations or references")
            result[qi, index[iid]] = weight
    if not bool((result.sum(1) > 0).all()):
        raise ValueError("Every training query needs its original positive")
    return result / result.sum(1, keepdim=True)


def gallery_loss(query_vectors: Any, gallery: Any, targets: Any, excluded: Any, temperature: float) -> Any:
    """Weighted soft-target contrastive loss; no explicit new semantic negatives."""
    import torch
    import torch.nn.functional as F
    logits = query_vectors @ gallery.T / temperature
    if bool(((targets > 0) & excluded).any()):
        raise ValueError("A positive cannot be masked as an excluded reference/ambiguous image")
    logits = logits.masked_fill(excluded, float("-inf"))
    log_prob = F.log_softmax(logits, dim=1)
    return -(targets * torch.where(targets > 0, log_prob, torch.zeros_like(log_prob))).sum(1).mean()


def query_scores(ranking: list[str], positives: set[str]) -> dict[str, float]:
    result = {}
    for k in CS419_CUTOFF_WEIGHTS:
        result[f"mAP@{k}"] = average_precision_at_k(ranking, positives, k)
        result[f"Recall@{k}"] = recall_at_k(ranking, positives, k)
    return result


def overall(per_query: dict[str, np.ndarray]) -> float:
    ap = sum(w * float(per_query[f"mAP@{k}"].mean()) for k, w in CS419_CUTOFF_WEIGHTS.items())
    rec = sum(w * float(per_query[f"Recall@{k}"].mean()) for k, w in CS419_CUTOFF_WEIGHTS.items())
    return 2 * ap * rec / (ap + rec) if ap + rec else 0.0


def paired_summary(baseline: list[dict], augmented: list[dict], groups: list[str],
                   repeats: int, seed: int) -> dict:
    """Bootstrap connected val groups, averaging paired seeds before resampling."""
    if not baseline or len(baseline) != len(augmented) or not groups:
        raise ValueError("Expected paired seeds and a nonempty validation set")
    keys = list(baseline[0])
    n = len(groups)
    if any(len(v) != n for run in baseline + augmented for v in run.values()):
        raise ValueError("Mismatched validation queries")
    base = {k: np.mean([run[k] for run in baseline], axis=0) for k in keys}
    aug = {k: np.mean([run[k] for run in augmented], axis=0) for k in keys}
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        by_group[group].append(i)
    members = list(by_group.values())
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        samples.append(overall({k: v[idx] for k, v in aug.items()}) - overall({k: v[idx] for k, v in base.items()}))
    delta = overall(aug) - overall(base)
    per_seed = [overall(b) - overall(a) for a, b in zip(baseline, augmented)]
    interval = np.percentile(samples, [2.5, 97.5]).tolist()
    return {"primary_metric": "Overall_Score", "baseline_mean_seed_score": float(np.mean([overall(x) for x in baseline])),
            "teacher_mean_seed_score": float(np.mean([overall(x) for x in augmented])),
            "delta_of_seed_averaged_metrics": delta, "per_seed_deltas": per_seed,
            "group_bootstrap_95pct": interval, "validation_groups": len(members),
            "interpretation": "consistent_positive_on_CIRR_val" if interval[0] > 0 and all(d > 0 for d in per_seed)
                              else "no_consistent_improvement_demonstrated",
            "limitations": "Validation-only, not unseen test proof. CI resamples connected image groups; "
                           "seed variation is reported separately, not covered by this interval."}
