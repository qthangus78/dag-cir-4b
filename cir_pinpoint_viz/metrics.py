"""Standalone CS419 & PinPoint metric computation, per-query analysis, and run comparison."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


CS419_CUTOFF_WEIGHTS: dict[int, float] = {1: 0.30, 5: 0.20, 10: 0.20, 25: 0.15, 50: 0.15}
DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 25, 50)


@dataclass(slots=True)
class QueryEvalRecord:
    query_id: str
    ap1: float
    ap5: float
    ap10: float
    ap25: float
    ap50: float
    recall1: float
    recall5: float
    recall10: float
    recall25: float
    recall50: float
    hit1: float
    hit10: float
    hit50: float
    neg10_count: int
    neg_recall10: float
    ap10_no_hn: float
    first_pos_rank: int | None
    first_neg_rank: int | None
    stage1_first_pos_rank: int | None
    rank_gain: int | None
    n_pos: int
    n_neg: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "ap1": round(self.ap1, 5),
            "ap5": round(self.ap5, 5),
            "ap10": round(self.ap10, 5),
            "ap25": round(self.ap25, 5),
            "ap50": round(self.ap50, 5),
            "recall1": round(self.recall1, 5),
            "recall5": round(self.recall5, 5),
            "recall10": round(self.recall10, 5),
            "recall25": round(self.recall25, 5),
            "recall50": round(self.recall50, 5),
            "hit1": self.hit1,
            "hit10": self.hit10,
            "hit50": self.hit50,
            "neg10_count": self.neg10_count,
            "neg_recall10": round(self.neg_recall10, 5),
            "ap10_no_hn": round(self.ap10_no_hn, 5),
            "first_pos_rank": self.first_pos_rank,
            "first_neg_rank": self.first_neg_rank,
            "stage1_first_pos_rank": self.stage1_first_pos_rank,
            "rank_gain": self.rank_gain,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
        }


def average_precision_at_k(
    ranked_ids: list[str],
    positives: set[str],
    k: int,
    denominator: str = "min_k_positives",
) -> float:
    if not positives or k <= 0:
        return 0.0
    hits = 0
    sum_prec = 0.0
    seen: set[str] = set()
    for rank_idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if doc_id in positives:
            hits += 1
            sum_prec += hits / float(rank_idx)
    denom = min(len(positives), k) if denominator == "min_k_positives" else len(positives)
    return sum_prec / float(denom) if denom > 0 else 0.0


def precision_at_k(ranked_ids: list[str], positives: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(dict.fromkeys(ranked_ids[:k]))
    return sum(1 for doc in top if doc in positives) / float(k)


def recall_at_k(ranked_ids: list[str], positives: set[str], k: int) -> float:
    if not positives or k <= 0:
        return 0.0
    return len(set(ranked_ids[:k]) & positives) / float(len(positives))


def neg_recall_at_k(ranked_ids: list[str], negatives: set[str], k: int) -> float:
    if not negatives or k <= 0:
        return 0.0
    denom = min(len(negatives), k)
    return len(set(ranked_ids[:k]) & negatives) / float(denom)


def first_match_rank(ranked_ids: list[str], targets: set[str]) -> int | None:
    if not targets:
        return None
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in targets:
            return idx
    return None


def evaluate_single_query(
    query_id: str,
    ranked_ids: list[str],
    positives: set[str],
    hard_negatives: set[str],
    stage1_ids: list[str] | None = None,
    denominator: str = "min_k_positives",
) -> QueryEvalRecord:
    ap1 = average_precision_at_k(ranked_ids, positives, 1, denominator)
    ap5 = average_precision_at_k(ranked_ids, positives, 5, denominator)
    ap10 = average_precision_at_k(ranked_ids, positives, 10, denominator)
    ap25 = average_precision_at_k(ranked_ids, positives, 25, denominator)
    ap50 = average_precision_at_k(ranked_ids, positives, 50, denominator)

    r1 = recall_at_k(ranked_ids, positives, 1)
    r5 = recall_at_k(ranked_ids, positives, 5)
    r10 = recall_at_k(ranked_ids, positives, 10)
    r25 = recall_at_k(ranked_ids, positives, 25)
    r50 = recall_at_k(ranked_ids, positives, 50)

    top10 = list(dict.fromkeys(ranked_ids[:10]))
    top50 = list(dict.fromkeys(ranked_ids[:50]))
    hit1 = 1.0 if (top10[:1] and top10[0] in positives) else 0.0
    hit10 = 1.0 if any(d in positives for d in top10) else 0.0
    hit50 = 1.0 if any(d in positives for d in top50) else 0.0

    neg10_count = sum(1 for d in top10 if d in hard_negatives)
    neg_rec10 = neg_recall_at_k(ranked_ids, hard_negatives, 10)
    if hard_negatives:
        filtered = [d for d in ranked_ids if d not in hard_negatives]
        ap10_no_hn = average_precision_at_k(filtered, positives, 10, denominator)
    else:
        ap10_no_hn = ap10

    fp_rank = first_match_rank(ranked_ids, positives)
    fn_rank = first_match_rank(ranked_ids, hard_negatives)
    s1_fp_rank = first_match_rank(stage1_ids, positives) if stage1_ids else None
    rank_gain = (s1_fp_rank - fp_rank) if (s1_fp_rank is not None and fp_rank is not None) else None

    return QueryEvalRecord(
        query_id=query_id,
        ap1=ap1,
        ap5=ap5,
        ap10=ap10,
        ap25=ap25,
        ap50=ap50,
        recall1=r1,
        recall5=r5,
        recall10=r10,
        recall25=r25,
        recall50=r50,
        hit1=hit1,
        hit10=hit10,
        hit50=hit50,
        neg10_count=neg10_count,
        neg_recall10=neg_rec10,
        ap10_no_hn=ap10_no_hn,
        first_pos_rank=fp_rank,
        first_neg_rank=fn_rank,
        stage1_first_pos_rank=s1_fp_rank,
        rank_gain=rank_gain,
        n_pos=len(positives),
        n_neg=len(hard_negatives),
    )


def aggregate_metrics(
    records: Iterable[QueryEvalRecord],
    base_query_map: dict[str, str] | None = None,
    ranked_map: dict[str, list[str]] | None = None,
    positives_map: dict[str, set[str]] | None = None,
) -> dict[str, float]:
    recs = list(records)
    if not recs:
        return {}
    n = float(len(recs))
    metrics: dict[str, float] = {"num_evaluated_queries": n}

    map_means: dict[int, float] = {}
    rec_means: dict[int, float] = {}
    for k in DEFAULT_KS:
        ap_vals = [getattr(r, f"ap{k}") for r in recs]
        rec_vals = [getattr(r, f"recall{k}") for r in recs]
        map_means[k] = float(np.mean(ap_vals))
        rec_means[k] = float(np.mean(rec_vals))
        metrics[f"mAP@{k}"] = round(map_means[k], 5)
        metrics[f"Recall@{k}"] = round(rec_means[k], 5)

    metrics["HitRate@1"] = round(float(np.mean([r.hit1 for r in recs])), 5)
    metrics["HitRate@10"] = round(float(np.mean([r.hit10 for r in recs])), 5)
    metrics["HitRate@50"] = round(float(np.mean([r.hit50 for r in recs])), 5)

    map10 = map_means[10]
    map10_no_hn = float(np.mean([r.ap10_no_hn for r in recs]))
    metrics["mAP@10_no_hn"] = round(map10_no_hn, 5)
    metrics["Delta_mAP_pct"] = round(100.0 * (map10_no_hn - map10) / map10, 3) if map10 > 1e-8 else 0.0
    metrics["NegRecall@10"] = round(float(np.mean([r.neg_recall10 for r in recs])), 5)
    metrics["NegContaminated_pct"] = round(100.0 * sum(1 for r in recs if r.neg10_count > 0) / n, 2)

    weighted_map = sum(CS419_CUTOFF_WEIGHTS[k] * map_means[k] for k in DEFAULT_KS)
    weighted_rec = sum(CS419_CUTOFF_WEIGHTS[k] * rec_means[k] for k in DEFAULT_KS)
    overall = (2.0 * weighted_map * weighted_rec / (weighted_map + weighted_rec)) if (weighted_map + weighted_rec) > 0 else 0.0
    metrics["Overall_Score"] = round(overall, 5)

    if base_query_map:
        ap_buckets: dict[str, list[float]] = defaultdict(list)
        p10_buckets: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            bq = base_query_map.get(r.query_id)
            if bq:
                ap_buckets[bq].append(r.ap10)
                if ranked_map is not None and positives_map is not None:
                    p10_buckets[bq].append(precision_at_k(ranked_map.get(r.query_id, []), positives_map.get(r.query_id, set()), 10))
        ap_spreads = [max(v) - min(v) for v in ap_buckets.values() if len(v) > 1]
        metrics["Ling_Sens"] = round(float(np.mean(ap_spreads)) if ap_spreads else 0.0, 5)
        if p10_buckets:
            p10_spreads = [max(v) - min(v) for v in p10_buckets.values() if len(v) > 1]
            metrics["Ling_Sens_P10"] = round(float(np.mean(p10_spreads)) if p10_spreads else 0.0, 5)
        metrics["Paraphrase_Clusters"] = float(len([v for v in ap_buckets.values() if len(v) > 1]))
    else:
        metrics["Ling_Sens"] = 0.0

    fp_ranks = [r.first_pos_rank for r in recs if r.first_pos_rank is not None]
    metrics["Median_First_Hit"] = float(np.median(fp_ranks)) if fp_ranks else 0.0
    return metrics


def compute_slice_breakdowns(
    records_by_qid: dict[str, QueryEvalRecord],
    queries_meta: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Compute metric breakdowns across key semantic/metadata slices."""
    dimensions = [
        ("query_category", "Category"),
        ("l1_interest", "L1 Interest"),
        ("skin_tone_bucket", "Skin Tone"),
        ("modality_mode", "Image Count"),
        ("syntax_style", "Instruction Style"),
        ("length_category", "Length"),
        ("has_negation", "Negation Cue"),
    ]
    out: dict[str, list[dict[str, Any]]] = {}
    for field_key, _ in dimensions:
        buckets: dict[str, list[QueryEvalRecord]] = defaultdict(list)
        for qid, rec in records_by_qid.items():
            meta = queries_meta.get(qid, {})
            val = meta.get(field_key)
            if val is None or val == "":
                continue
            label = "Yes" if val is True else ("No" if val is False else str(val))
            buckets[label].append(rec)
        if len(buckets) <= 1 and field_key in ("query_category", "l1_interest", "skin_tone_bucket"):
            continue
        rows = []
        for slice_name, slice_recs in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            agg = aggregate_metrics(slice_recs)
            rows.append({
                "slice": slice_name,
                "count": len(slice_recs),
                "mAP@10": agg.get("mAP@10", 0.0),
                "Recall@10": agg.get("Recall@10", 0.0),
                "Recall@50": agg.get("Recall@50", 0.0),
                "Overall_Score": agg.get("Overall_Score", 0.0),
                "NegRecall@10": agg.get("NegRecall@10", 0.0),
                "HitRate@1": agg.get("HitRate@1", 0.0),
            })
        out[field_key] = rows
    return out


def compare_two_runs(
    eval_a: dict[str, QueryEvalRecord],
    eval_b: dict[str, QueryEvalRecord],
    preds_a: dict[str, list[str]],
    preds_b: dict[str, list[str]],
    positives_map: dict[str, set[str]],
    queries_meta: dict[str, dict[str, Any]],
    base_query_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare Run B minus Run A on their shared evaluated queries."""
    shared_qids = [qid for qid in eval_a if qid in eval_b]
    if not shared_qids:
        return {"shared_queries": 0}

    recs_a = [eval_a[q] for q in shared_qids]
    recs_b = [eval_b[q] for q in shared_qids]
    agg_a = aggregate_metrics(recs_a, base_query_map=base_query_map)
    agg_b = aggregate_metrics(recs_b, base_query_map=base_query_map)

    deltas: dict[str, float] = {}
    for key in ("Overall_Score", "mAP@1", "mAP@5", "mAP@10", "mAP@25", "mAP@50", "Recall@1", "Recall@10", "Recall@50", "NegRecall@10", "Delta_mAP_pct", "Ling_Sens"):
        if key in agg_a and key in agg_b:
            deltas[key] = round(agg_b[key] - agg_a[key], 5)

    wins = 0
    losses = 0
    ties = 0
    only_a_hit50 = 0
    only_b_hit50 = 0
    both_hit50 = 0
    neither_hit50 = 0
    per_query_diffs: list[dict[str, Any]] = []

    for qid in shared_qids:
        ra = eval_a[qid]
        rb = eval_b[qid]
        delta_ap10 = round(rb.ap10 - ra.ap10, 5)
        if delta_ap10 > 1e-6:
            wins += 1
        elif delta_ap10 < -1e-6:
            losses += 1
        else:
            ties += 1

        ha = ra.hit50 > 0
        hb = rb.hit50 > 0
        if ha and hb:
            both_hit50 += 1
        elif ha and not hb:
            only_a_hit50 += 1
        elif hb and not ha:
            only_b_hit50 += 1
        else:
            neither_hit50 += 1

        # Rank delta: positive means B placed first positive higher (smaller rank number)
        rank_delta = None
        if ra.first_pos_rank is not None and rb.first_pos_rank is not None:
            rank_delta = ra.first_pos_rank - rb.first_pos_rank
        elif ra.first_pos_rank is None and rb.first_pos_rank is not None:
            rank_delta = 51 - rb.first_pos_rank
        elif ra.first_pos_rank is not None and rb.first_pos_rank is None:
            rank_delta = ra.first_pos_rank - 51

        # Pool overlap @50
        set_a = set(preds_a.get(qid, [])[:50])
        set_b = set(preds_b.get(qid, [])[:50])
        union_n = len(set_a | set_b)
        jaccard50 = round(len(set_a & set_b) / union_n, 3) if union_n else 0.0

        meta = queries_meta.get(qid, {})
        per_query_diffs.append({
            "query_id": qid,
            "instruction": meta.get("instruction", ""),
            "category": meta.get("query_category", ""),
            "multi_image": meta.get("is_multi_image", False),
            "ap10_a": round(ra.ap10, 5),
            "ap10_b": round(rb.ap10, 5),
            "delta_ap10": delta_ap10,
            "first_pos_a": ra.first_pos_rank,
            "first_pos_b": rb.first_pos_rank,
            "rank_delta": rank_delta,
            "neg10_a": ra.neg10_count,
            "neg10_b": rb.neg10_count,
            "jaccard50": jaccard50,
        })

    # Slice comparison
    slices_a = compute_slice_breakdowns({q: eval_a[q] for q in shared_qids}, queries_meta)
    slices_b = compute_slice_breakdowns({q: eval_b[q] for q in shared_qids}, queries_meta)
    slice_deltas: dict[str, list[dict[str, Any]]] = {}
    for dim, rows_a in slices_a.items():
        map_b = {r["slice"]: r for r in slices_b.get(dim, [])}
        merged = []
        for ra in rows_a:
            rb = map_b.get(ra["slice"], {})
            merged.append({
                "slice": ra["slice"],
                "count": ra["count"],
                "mAP10_a": ra["mAP@10"],
                "mAP10_b": rb.get("mAP@10", 0.0),
                "delta_mAP10": round(rb.get("mAP@10", 0.0) - ra["mAP@10"], 5),
                "Recall50_a": ra["Recall@50"],
                "Recall50_b": rb.get("Recall@50", 0.0),
                "NegRecall10_a": ra["NegRecall@10"],
                "NegRecall10_b": rb.get("NegRecall@10", 0.0),
            })
        slice_deltas[dim] = merged

    top_wins = sorted(per_query_diffs, key=lambda x: (-x["delta_ap10"], -(x["rank_delta"] or 0)))[:40]
    top_losses = sorted(per_query_diffs, key=lambda x: (x["delta_ap10"], (x["rank_delta"] or 0)))[:40]

    return {
        "shared_queries": len(shared_qids),
        "metrics_a": agg_a,
        "metrics_b": agg_b,
        "deltas": deltas,
        "outcomes": {"b_wins": wins, "b_losses": losses, "ties": ties},
        "pool50_complementarity": {
            "both_hit50": both_hit50,
            "only_a_hit50": only_a_hit50,
            "only_b_hit50": only_b_hit50,
            "neither_hit50": neither_hit50,
            "union_hit50": both_hit50 + only_a_hit50 + only_b_hit50,
        },
        "slice_deltas": slice_deltas,
        "top_wins": top_wins,
        "top_losses": top_losses,
        "all_diffs": per_query_diffs,
    }
