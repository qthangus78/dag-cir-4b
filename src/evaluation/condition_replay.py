"""Replay verifier aggregations offline from the raw scores of one Stage 2 run.

`AutonomousCIRPipeline.rerank_record_detail` stores, per query, the candidate order,
the holistic P(yes) and (on the per-condition route) each condition's satisfaction.
From those raw numbers every aggregation can be rebuilt without a GPU, so one run
compares the holistic verifier with all per-condition variants on the same
candidates. Queries the splitter left ambiguous keep their holistic score in every
variant, which is exactly what the pipeline does online.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from src.data.handoff import ConditionSet
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import average_precision_at_k, evaluate_predictions
from src.models.condition_verifier import AggregationConfig, aggregate
from src.pipeline.stages import Stage1Record, fuse_record

HOLISTIC = "holistic"


@dataclass(slots=True)
class Variant:
    name: str
    aggregation: AggregationConfig | None  # None = holistic score only


def default_variants(soft_weight: float = 0.5, uncertainty_band: float = 0.1) -> list[Variant]:
    variants = [Variant(HOLISTIC, None)]
    for method in ("geomean", "mean", "min"):
        for include_holistic in (True, False):
            cfg = AggregationConfig(method=method, include_holistic=include_holistic,
                                    soft_weight=soft_weight, uncertainty_band=uncertainty_band)
            variants.append(Variant(cfg.name, cfg))
    return variants


def has_conditions(detail: dict[str, Any]) -> bool:
    return bool(detail.get("condition_scores"))


def variant_probs(detail: dict[str, Any], variant: Variant) -> dict[str, float]:
    """P per candidate for one variant; ambiguous queries fall back to the holistic score."""
    ids = list(detail["candidate_ids"])
    holistic = detail.get("holistic")
    if variant.aggregation is None or not has_conditions(detail):
        if holistic is None:
            raise ValueError("The holistic score is missing from this verifier detail.")
        return {cid: float(p) for cid, p in zip(ids, holistic, strict=True)}
    conditions = ConditionSet.from_dict(detail["conditions"]).conditions
    scores = detail["condition_scores"]
    out = {}
    for i, cid in enumerate(ids):
        h = None if holistic is None else float(holistic[i])
        out[cid] = aggregate({key: float(values[i]) for key, values in scores.items()},
                             conditions, h, variant.aggregation)
    return out


def replay(records: dict[str, Stage1Record], details: dict[str, dict[str, Any]], fusion_cfg: dict[str, Any],
           top_k: int, variants: list[Variant]) -> dict[str, list[QueryPrediction]]:
    """Rankings per variant: `<name>/fused` (with Stage 1 fusion) and `<name>/verifier`."""
    out: dict[str, list[QueryPrediction]] = {}
    for query_id, detail in details.items():
        record = records[query_id]
        for variant in variants:
            probs = variant_probs(detail, variant)
            fused = [c.image_id for c in fuse_record(record, probs, fusion_cfg, top_k)]
            verifier = sorted(probs, key=lambda cid: (-probs[cid], cid))[:top_k]
            out.setdefault(f"{variant.name}/fused", []).append(QueryPrediction(query_id, fused))
            out.setdefault(f"{variant.name}/verifier", []).append(QueryPrediction(query_id, verifier))
    return out


def per_query_ap(predictions: list[QueryPrediction], qrels: dict[str, RelevanceJudgment], k: int) -> dict[str, float]:
    return {p.query_id: average_precision_at_k(p.ranked_image_ids, qrels[p.query_id].positive_ids, k)
            for p in predictions if p.query_id in qrels}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], *, samples: int = 10_000,
                     seed: int = 0) -> dict[str, float]:
    """Mean of b - a over shared queries, with a 95% bootstrap interval and P(b <= a)."""
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return {"queries": 0}
    diffs = [b[k] - a[k] for k in keys]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {
        "queries": n, "mean_diff": sum(diffs) / n,
        "ci95_low": means[int(0.025 * samples)], "ci95_high": means[int(0.975 * samples) - 1],
        "p_not_better": sum(m <= 0 for m in means) / samples,
        "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
    }


def compare(rankings: dict[str, list[QueryPrediction]], qrels: dict[str, RelevanceJudgment],
            subsets: dict[str, set[str]], *, baseline: str = f"{HOLISTIC}/fused", k: int = 10,
            samples: int = 10_000) -> dict[str, Any]:
    """Metrics of every ranking on every query subset, plus a paired test against the baseline."""
    report: dict[str, Any] = {}
    for subset, ids in subsets.items():
        sub_qrels = {qid: qrels[qid] for qid in ids if qid in qrels}
        if not sub_qrels:
            continue
        rows: dict[str, Any] = {}
        base = per_query_ap([p for p in rankings[baseline] if p.query_id in sub_qrels], sub_qrels, k)
        for name, predictions in rankings.items():
            preds = [p for p in predictions if p.query_id in sub_qrels]
            rows[name] = {"metrics": evaluate_predictions(preds, sub_qrels, precision=6)}
            if name != baseline:
                rows[name][f"vs_{baseline}_AP@{k}"] = paired_bootstrap(
                    base, per_query_ap(preds, sub_qrels, k), samples=samples)
        report[subset] = {"queries": len(sub_qrels), "rankings": rows}
    return report
