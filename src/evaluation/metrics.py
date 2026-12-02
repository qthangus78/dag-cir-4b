"""Official CS419 & PinPoint Composed Image Retrieval Evaluation Metrics.

Computes:
- Primary Competition Metrics (Slide 6):
  - `mAP@K` for K in {1, 5, 10, 25, 50}
  - `Recall@K` for K in {1, 5, 10, 25, 50}
- Deep Analysis / PinPoint Diagnostic Metrics (Slide 4 & Slide 8):
  - `mAP@10_no_hn` (mAP@10 when explicit hard negatives are filtered out)
  - `Delta_mAP_pct` = 100 * (mAP@10_no_hn - mAP@10) / mAP@10 (lower is better)
  - `NegRecall@10` = |top-10 ∩ negatives| / min(|negatives|, 10) (lower is better)
  - `Ling_Sens` (average AP@10 range across paraphrases of the same base query, lower
    is better; paper Eq. 2. The released evaluate.py uses P@10 instead.)
  Definitions follow pinterest/pinpoint-dataset `utils/metrics.py` and `evaluate.py`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from src.data.schemas import QueryPrediction, RelevanceJudgment


AP_DENOMINATORS = ("min_k_positives", "positives")


def average_precision_at_k(
    ranked_ids: list[str],
    positives: set[str],
    k: int,
    denominator: str = "min_k_positives",
) -> float:
    """Truncated AP@K.

    `denominator="min_k_positives"` (default, current behavior) divides by
    min(|positives|, K); `"positives"` divides by |positives|. Which one the
    organizers use is still open (requirements §11 Q3).
    """
    if denominator not in AP_DENOMINATORS:
        raise ValueError(f"denominator must be one of {AP_DENOMINATORS}, got '{denominator}'")
    if not positives or k <= 0:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    seen: set[str] = set()
    for rank_idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if doc_id in positives:
            hits += 1
            sum_precisions += hits / float(rank_idx)
    denom = min(len(positives), k) if denominator == "min_k_positives" else len(positives)
    return sum_precisions / float(denom)


def recall_at_k(ranked_ids: list[str], positives: set[str], k: int) -> float:
    """Standard IR Recall@K = |Retrieved@K ∩ Positives| / |Positives|."""
    if not positives or k <= 0:
        return 0.0
    top_set = set(ranked_ids[:k])
    return len(top_set & positives) / float(len(positives))


def neg_recall_at_k(ranked_ids: list[str], negatives: set[str], k: int) -> float:
    """Official PinPoint NegRecall@K = |top-K ∩ negatives| / min(|negatives|, K)."""
    if not negatives or k <= 0:
        return 0.0
    hits = len(set(ranked_ids[:k]) & negatives)
    return hits / float(min(len(negatives), k))


def hit_rate_at_k(ranked_ids: list[str], positives: set[str], k: int) -> float:
    """Binary Recall@K (used by CIRR single-positive evaluation): 1 if any positive in Top-K."""
    if not positives or k <= 0:
        return 0.0
    return 1.0 if any(doc_id in positives for doc_id in ranked_ids[:k]) else 0.0


def evaluate_predictions(
    predictions: Iterable[QueryPrediction],
    qrels: dict[str, RelevanceJudgment],
    ks: tuple[int, ...] = (1, 5, 10, 25, 50),
    ap_denominator: str = "min_k_positives",
) -> dict[str, float]:
    pred_map = {p.query_id: p.ranked_image_ids for p in predictions}
    evaluated_qids = [qid for qid in qrels if qid in pred_map and qrels[qid].positive_ids]
    if not evaluated_qids:
        return {}

    metrics: dict[str, float] = {"num_evaluated_queries": float(len(evaluated_qids))}

    for k in ks:
        ap_scores = [
            average_precision_at_k(pred_map[qid], qrels[qid].positive_ids, k, ap_denominator)
            for qid in evaluated_qids
        ]
        rec_scores = [
            recall_at_k(pred_map[qid], qrels[qid].positive_ids, k)
            for qid in evaluated_qids
        ]
        hit_scores = [
            hit_rate_at_k(pred_map[qid], qrels[qid].positive_ids, k)
            for qid in evaluated_qids
        ]
        metrics[f"mAP@{k}"] = round(float(np.mean(ap_scores)), 5)
        metrics[f"Recall@{k}"] = round(float(np.mean(rec_scores)), 5)
        metrics[f"HitRate@{k}"] = round(float(np.mean(hit_scores)), 5)

    # PinPoint Explicit Hard-Negative Diagnostics (@10)
    ap10_list: list[float] = []
    ap10_no_hn_list: list[float] = []
    neg_rec10_list: list[float] = []
    paraphrase_buckets: dict[str, list[float]] = defaultdict(list)

    for qid in evaluated_qids:
        ranked = pred_map[qid]
        rel = qrels[qid]
        ap10 = average_precision_at_k(ranked, rel.positive_ids, 10, ap_denominator)
        ap10_list.append(ap10)

        if rel.hard_negative_ids:
            # Official PinPoint: drop negatives from the FULL list, then truncate to 10.
            filtered_ranked = [d for d in ranked if d not in rel.hard_negative_ids]
            ap10_no_hn_list.append(
                average_precision_at_k(filtered_ranked, rel.positive_ids, 10, ap_denominator)
            )
        else:
            ap10_no_hn_list.append(ap10)
        # Official PinPoint averages over every query (0.0 when it has no negatives).
        neg_rec10_list.append(neg_recall_at_k(ranked, rel.hard_negative_ids, 10))

        if rel.base_query_id:
            paraphrase_buckets[rel.base_query_id].append(ap10)

    map10 = float(np.mean(ap10_list))  # unrounded, for the ratio below
    map10_no_hn = float(np.mean(ap10_no_hn_list)) if ap10_no_hn_list else map10
    metrics["mAP@10_no_hn"] = round(map10_no_hn, 5)
    # Official PinPoint `pct_increase_mAP@10_noNeg`: (no_hn - all) / all, as in the
    # course baseline table (e.g. MMRet-CLIP-L: (0.197 - 0.178) / 0.178 ~ 10.9%).
    if map10 > 1e-8:
        metrics["Delta_mAP_pct"] = round(100.0 * (map10_no_hn - map10) / map10, 3)
    else:
        metrics["Delta_mAP_pct"] = 0.0

    if any(qrels[qid].hard_negative_ids for qid in evaluated_qids):
        metrics["NegRecall@10"] = round(float(np.mean(neg_rec10_list)), 5)

    multi_para_ranges = [
        max(vals) - min(vals) for vals in paraphrase_buckets.values() if len(vals) >= 2
    ]
    if multi_para_ranges:
        metrics["Ling_Sens"] = round(float(np.mean(multi_para_ranges)), 5)

    # Composite reference score across K = {1, 5, 10, 25, 50}
    mean_map = float(np.mean([metrics[f"mAP@{k}"] for k in ks]))
    mean_rec = float(np.mean([metrics[f"Recall@{k}"] for k in ks]))
    metrics["Composite_Score"] = round(0.5 * mean_map + 0.5 * mean_rec, 5)
    return metrics


def format_metrics_markdown(metrics: dict[str, float]) -> str:
    if not metrics:
        return "_No ground-truth qrels available for evaluation._"
    ks = [1, 5, 10, 25, 50]
    header = "| Metric | " + " | ".join(f"@{k}" for k in ks) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in ks) + " |"
    map_row = "| **mAP@K** | " + " | ".join(f"{metrics.get(f'mAP@{k}', 0.0):.4f}" for k in ks) + " |"
    rec_row = "| **Recall@K** | " + " | ".join(f"{metrics.get(f'Recall@{k}', 0.0):.4f}" for k in ks) + " |"
    hit_row = "| **HitRate@K** | " + " | ".join(f"{metrics.get(f'HitRate@{k}', 0.0):.4f}" for k in ks) + " |"

    extra = [
        "",
        f"- **Composite Score**: `{metrics.get('Composite_Score', 0.0):.4f}`",
        f"- **mAP@10 (w/o Hard Negatives)**: `{metrics.get('mAP@10_no_hn', 0.0):.4f}` (`ΔmAP↓ = {metrics.get('Delta_mAP_pct', 0.0):.2f}%`)",
    ]
    if "NegRecall@10" in metrics:
        extra.append(f"- **Explicit Negative Recall@10 (`NegRecall@10↓`)**: `{metrics['NegRecall@10']:.4f}`")
    if "Ling_Sens" in metrics:
        extra.append(f"- **Linguistic Paraphrase Sensitivity (`Ling. Sens.↓`)**: `{metrics['Ling_Sens']:.4f}`")

    return "\n".join([header, sep, map_row, rec_row, hit_row, *extra])
