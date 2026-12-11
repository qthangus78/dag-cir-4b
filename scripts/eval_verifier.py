"""CLI Script: compare verifier scoring methods on one locked shortlist (CPU only).

Reads a shortlist, the verifier caches scored on it (`score_verifier_cache.py`)
and labels, then reports for stage-1 order, holistic and per-condition scoring:

- pairwise: fully correct image vs near miss (one violated requirement): win / tie / loss
- ranking:  mAP@K / Recall@K of the verifier-only order and of the pipeline fusion
- paired ΔmAP@10 (per_condition - holistic) with a group bootstrap CI, on all
  queries and on the role-resolved / multi-image / negation subsets
- fusion check: queries where the verifier improved but the fused rank got worse
- cost: model calls and scoring time per query, fallback share

Labels: `--labels` (dev labels, schema v1: positives, near misses, groups, tune/holdout)
or, without it, the dataset qrels from `--data-dir` (CIRR: target vs `img_set` hard
negatives as a near-miss proxy).

`--sweep` replays other aggregations from the raw cached scores; it is allowed on
the tune split only. Holdout runs report the locked configuration and nothing
else (decisions are frozen before holdout is opened). PinPoint is refused (DR-02).

    python scripts/eval_verifier.py --config configs/verifier_per_condition_fp16.yaml `
        --shortlist outputs/handoff/shortlist__a0_dev_tune.jsonl `
        --verifier outputs/verifier/verifier__phuc_a0_dev_tune_holistic.jsonl `
                   outputs/verifier/verifier__phuc_a0_dev_tune_per_condition.jsonl `
        --conditions outputs/handoff/conditions__rules_v1.jsonl `
        --labels data/dev_multi/labels.jsonl --data-dir data/dev_multi --subset tune --sweep `
        --out-dir outputs/verifier_eval/a0_dev_tune
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.data.handoff import (
    ConditionSet,
    DevLabel,
    HandoffError,
    ShortlistEntry,
    VerifierScore,
    check_meta,
    file_sha256,
    guard_tuning_images,
    guard_tuning_paths,
    read_conditions,
    read_labels,
    read_shortlist,
    read_verifier,
    shortlist_image_ids,
)
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import AP_DENOMINATORS, average_precision_at_k, evaluate_predictions
from src.evaluation.verifier_eval import (
    PairCase,
    build_normalizer,
    fused_ranking,
    paired_delta,
    pairwise_preference,
    reaggregate,
    scores_by_query,
    stage1_record,
    stage1_scores,
    verifier_only_ranking,
)
from src.models.condition_verifier import AGGREGATIONS, AggregationConfig

KS = (1, 5, 10, 25, 50)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare holistic vs per-condition verifier scoring (model-free).")
    p.add_argument("--config", required=True, help="Fusion + default aggregation.")
    p.add_argument("--shortlist", type=Path, required=True)
    p.add_argument("--verifier", type=Path, nargs="+", required=True, help="Cache files (shards are merged).")
    p.add_argument("--conditions", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None, help="Dev labels (schema v1). Default: dataset qrels.")
    p.add_argument("--data-dir", default=None, help="Dataset dir (qrels when --labels is absent; guard check).")
    p.add_argument("--split", default="val")
    p.add_argument("--subset", choices=["tune", "holdout"], default="tune", help="Labels split to evaluate.")
    p.add_argument("--query-ids", type=Path, default=None,
                   help="JSON list restricting the queries (required for --sweep without --labels: the tune manifest).")
    p.add_argument("--sweep", action="store_true", help="Replay aggregation variants (tune only).")
    p.add_argument("--ap-denominator", choices=AP_DENOMINATORS, default="min_k_positives")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--allow-fallback", action="store_true", help="Accept stand-in model scores (debug).")
    return p.parse_args(argv)


def _load(args: argparse.Namespace) -> tuple[
    dict[str, ShortlistEntry], list[VerifierScore], dict[str, ConditionSet], dict[str, DevLabel] | None, dict[str, Any]
]:
    try:
        provenance: dict[str, Any] = {"shortlist": check_meta(args.shortlist), "verifier": []}
        shortlist = read_shortlist(args.shortlist)
        for v in args.verifier:
            provenance["verifier"].append(check_meta(v))
        rows = read_verifier(args.verifier)
        conditions = read_conditions(args.conditions, shortlist) if args.conditions else {}
        labels = read_labels(args.labels) if args.labels else None
    except HandoffError as exc:
        raise SystemExit(f"Invalid hand-off file: {exc}") from exc
    return shortlist, rows, conditions, labels, provenance


def _guard_paths(args: argparse.Namespace) -> None:
    # Labels here select configurations: the training-data rule applies (DR-02).
    # Layers 1-2 on every input BEFORE it is read; layer 3 once the image ids are known.
    guard_tuning_paths(
        "verifier-evaluation",
        [args.data_dir, args.labels, args.shortlist, args.conditions, args.query_ids, *args.verifier],
    )
    if args.sweep and args.subset != "tune":
        raise SystemExit("--sweep tunes the aggregation: tune split only. Holdout checks the locked config.")
    if args.sweep and args.labels is None and args.query_ids is None:
        raise SystemExit("--sweep without --labels needs --query-ids (the tune manifest), so holdout queries "
                         "can never take part in the selection.")


def _guard_content(shortlist: dict[str, ShortlistEntry]) -> None:
    guard_tuning_images("verifier-evaluation", shortlist_image_ids(shortlist))
    if any("pinpoint" in e.gallery_id.lower() for e in shortlist.values()):
        raise SystemExit("PinPoint shortlists are never used to compare or tune methods (DR-02).")


def _check_caches(
    rows: list[VerifierScore], provenance: dict[str, Any], args: argparse.Namespace
) -> tuple[list[str], str | None]:
    """Caches must come from this shortlist, one config per scoring. Returns (partial files, conditions source)."""
    sha = file_sha256(args.shortlist)
    partial = []
    for path, meta in zip(args.verifier, provenance["verifier"]):
        if meta.get("shortlist_sha256") != sha:
            raise SystemExit(f"{path.name} was scored on another shortlist (sha256 differs).")
        if meta.get("in_progress"):
            raise SystemExit(f"{path.name} is from an unfinished scoring run; resume it first.")
        if meta.get("scoring") == "per_condition" and meta.get("conditions_sha256") and (
            args.conditions is None or meta["conditions_sha256"] != file_sha256(args.conditions)
        ):
            raise SystemExit(f"{path.name} was scored with another conditions file: pass the same --conditions.")
        if not meta.get("complete", False):
            partial.append(path.name)
    for scoring in {r.scoring for r in rows}:
        ids = {r.config_id for r in rows if r.scoring == scoring}
        if len(ids) > 1:
            raise SystemExit(f"{scoring} rows mix configurations {sorted(ids)}: compare one config at a time.")
    refs = {r.conditions_ref for r in rows if r.conditions_ref and not r.fallback}
    gold = any(ref.endswith("/gold") for ref in refs)
    if gold and args.sweep:
        raise SystemExit("Gold (annotator-written) conditions are a diagnostic: --sweep is refused (CR-04).")
    return partial, ("gold" if gold else ("auto" if refs else None))


def _qrels_and_pairs(
    args: argparse.Namespace, shortlist: dict[str, ShortlistEntry], labels: dict[str, DevLabel] | None
) -> tuple[dict[str, RelevanceJudgment], list[PairCase], dict[str, str], str]:
    pairs: list[PairCase] = []
    groups: dict[str, str] = {}
    if labels is not None:
        qrels: dict[str, RelevanceJudgment] = {}
        for qid, lab in labels.items():
            if lab.split != args.subset or qid not in shortlist:
                continue
            negs = {n.id for n in lab.near_misses} | set(lab.hard_negative_ids)
            qrels[qid] = RelevanceJudgment(qid, set(lab.positive_ids), negs)
            groups[qid] = lab.group_id
            for pos in lab.positive_ids:
                for nm in lab.near_misses:
                    pairs.append(PairCase(qid, pos, nm.id, nm.violation))
        return qrels, pairs, groups, f"labels:{args.labels.name}:{args.subset}"
    if not args.data_dir:
        raise SystemExit("Give --labels or --data-dir (dataset qrels).")
    from src.data.cirr_dataset import CIRRDataset

    ds = CIRRDataset(args.data_dir, split=args.split)
    qrels = {q: ds.qrels[q] for q in shortlist if q in ds.qrels}
    for qid, rel in qrels.items():
        for pos in rel.positive_ids:
            for neg in sorted(rel.hard_negative_ids):
                pairs.append(PairCase(qid, pos, neg, "hard_negative"))
    return qrels, pairs, groups, f"dataset_qrels:{args.data_dir}:{args.split}"


def _metrics(rankings: dict[str, list[str]], qrels: dict[str, RelevanceJudgment], denom: str) -> dict[str, float]:
    preds = [QueryPrediction(query_id=q, ranked_image_ids=r) for q, r in rankings.items()]
    m = evaluate_predictions(preds, qrels, ks=KS, ap_denominator=denom)
    return {k: v for k, v in m.items() if k.startswith(("mAP@", "Recall@", "num_")) or k == "Overall_Score"}


def _ap10(rankings: dict[str, list[str]], qrels: dict[str, RelevanceJudgment], denom: str) -> dict[str, float]:
    return {q: average_precision_at_k(rankings.get(q, []), qrels[q].positive_ids, 10, denom) for q in qrels}


def _evaluate_method(
    name: str,
    scores: dict[str, dict[str, float]],
    shortlist: dict[str, ShortlistEntry],
    records: dict[str, Any],
    qrels: dict[str, RelevanceJudgment],
    pairs: list[PairCase],
    fusion_cfg: dict[str, Any],
    denom: str,
    fuse: bool = True,
) -> dict[str, Any]:
    only = {q: verifier_only_ranking(shortlist[q], scores.get(q, {})) for q in qrels}
    out: dict[str, Any] = {
        "method": name,
        "pairwise": pairwise_preference(scores, pairs).to_dict(),
        "verifier_only": _metrics(only, qrels, denom),
        "_ap10_only": _ap10(only, qrels, denom),
    }
    if fuse:
        fused = {q: fused_ranking(records[q], scores.get(q, {}), fusion_cfg) for q in qrels}
        out["fused"] = _metrics(fused, qrels, denom)
        out["_ap10_fused"] = _ap10(fused, qrels, denom)
    return out


def _cost(rows: list[VerifierScore]) -> dict[str, Any]:
    calls: dict[str, int] = defaultdict(int)
    ms: dict[str, float] = defaultdict(float)
    fallback: set[str] = set()
    uncertain = 0
    for r in rows:
        calls[r.query_id] += r.n_calls
        ms[r.query_id] += r.score_ms
        if r.fallback:
            fallback.add(r.query_id)
        uncertain += len(r.uncertain_conds)
    n = max(len(calls), 1)
    return {
        "n_queries": len(calls),
        "calls_per_query": round(sum(calls.values()) / n, 2),
        "score_ms_per_query": round(sum(ms.values()) / n, 1),
        "p95_score_ms_per_query": round(float(np.percentile(list(ms.values()), 95)), 1) if ms else None,
        "fallback_queries": len(fallback),
        "fallback_share": round(len(fallback) / n, 4),
        "uncertain_condition_scores": uncertain,
    }


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _md_table(results: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Phương án | Win | Tie | Cặp | mAP@10 verifier | mAP@10 sau trộn | R@1 sau trộn | R@10 sau trộn |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        pw, vo, fu = r["pairwise"], r["verifier_only"], r.get("fused", {})
        fmt = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731
        lines.append(
            f"| {r['method']} | {fmt(pw['win_rate'])} | {fmt(pw['tie_rate'])} | {pw['n_pairs']} | "
            f"{fmt(vo.get('mAP@10'))} | {fmt(fu.get('mAP@10'))} | {fmt(fu.get('Recall@1'))} | {fmt(fu.get('Recall@10'))} |"
        )
    return lines


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    _guard_paths(args)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    shortlist, rows, conditions, labels, provenance = _load(args)
    _guard_content(shortlist)
    if args.query_ids is not None:
        keep = set(json.loads(args.query_ids.read_text(encoding="utf-8")))
        shortlist = {q: e for q, e in shortlist.items() if q in keep}
        rows = [r for r in rows if r.query_id in keep]
    partial_caches, conditions_source = _check_caches(rows, provenance, args)
    if partial_caches:
        print(f"[eval_verifier] WARNING: partial caches (e.g. a --limit probe): {partial_caches}")

    pools = {r.pool_id for r in rows}
    pool_id = next(iter(shortlist.values())).pool_id if shortlist else None
    if pools - {pool_id}:
        raise SystemExit(f"Verifier rows from pools {sorted(pools)} do not match shortlist pool {pool_id!r}.")
    model_fb = sorted({r.batch_id for r in rows if r.model_fallback})
    if model_fb and not args.allow_fallback:
        raise SystemExit(f"Rows scored by a stand-in model ({model_fb}). Rescore with the real model.")

    qrels, pairs, groups, label_source = _qrels_and_pairs(args, shortlist, labels)
    if not qrels:
        raise SystemExit("No labelled query of the shortlist is in scope.")

    by_scoring: dict[str, list[VerifierScore]] = defaultdict(list)
    for r in rows:
        if r.query_id in qrels:
            by_scoring[r.scoring].append(r)
    coverage: dict[str, Any] = {}
    for s, rs in by_scoring.items():
        have = scores_by_query(rs)
        incomplete = sorted(q for q in qrels if len(have.get(q, {})) < len(shortlist[q].candidates))
        coverage[s] = {"incomplete_queries": len(incomplete), "examples": incomplete[:5]}
        if incomplete:
            print(f"[eval_verifier] WARNING: {s}: {len(incomplete)} queries not fully scored (e.g. {incomplete[:3]})")
    # Compare methods on the same queries only: those every scoring covered fully.
    have_by_scoring = [scores_by_query(rs) for rs in by_scoring.values()]
    scope = {
        q for q in qrels
        if all(len(have.get(q, {})) >= len(shortlist[q].candidates) for have in have_by_scoring)
    }
    excluded = len(qrels) - len(scope)
    if not scope:
        raise SystemExit("No query is fully scored by every verifier cache.")
    qrels = {q: v for q, v in qrels.items() if q in scope}
    pairs = [p for p in pairs if p.query_id in scope]
    by_scoring = {s: [r for r in rs if r.query_id in scope] for s, rs in by_scoring.items()}

    normalizer = build_normalizer(cfg)
    records = {q: stage1_record(shortlist[q], normalizer) for q in qrels}
    fusion_cfg = cfg.get("fusion", {}) or {}
    denom = args.ap_denominator

    results = [
        _evaluate_method("stage1", stage1_scores(shortlist), shortlist, records, qrels, pairs, fusion_cfg, denom, fuse=False)
    ]
    results[0]["fused"] = _metrics({q: [c.id for c in shortlist[q].candidates] for q in qrels}, qrels, denom)
    results[0]["_ap10_fused"] = _ap10({q: [c.id for c in shortlist[q].candidates] for q in qrels}, qrels, denom)
    named: dict[str, dict[str, Any]] = {"stage1": results[0]}
    for s in ("holistic", "per_condition"):
        if by_scoring.get(s):
            res = _evaluate_method(s, scores_by_query(by_scoring[s]), shortlist, records, qrels, pairs, fusion_cfg, denom)
            res["cost"] = _cost(by_scoring[s])
            results.append(res)
            named[s] = res

    sweep: list[dict[str, Any]] = []
    if args.sweep and by_scoring.get("per_condition"):
        base = AggregationConfig.from_cfg((cfg.get("condition_scoring", {}) or {}).get("aggregation"))
        for method, inc_h, floor in itertools.product(AGGREGATIONS, (True, False), (None, 0.5)):
            agg = AggregationConfig(method, inc_h, base.soft_weight, base.uncertainty_band, floor)
            sc = reaggregate(by_scoring["per_condition"], conditions, agg)
            res = _evaluate_method(f"per_condition[{agg.name}]", sc, shortlist, records, qrels, pairs, fusion_cfg, denom)
            sweep.append(res)
        sweep.sort(key=lambda r: -r["fused"]["mAP@10"])

    # Subsets for H2: role-resolved queries are those scored per condition without fallback.
    resolved = {r.query_id for r in by_scoring.get("per_condition", []) if not r.fallback}
    subsets = {
        "all": set(qrels),
        "role_resolved": resolved & set(qrels),
        "multi_image": {q for q in qrels if len(shortlist[q].reference_ids) > 1},
        "negation": {q for q in qrels if records[q].has_negation}
        | {q for q in qrels if any(c.negated for c in (conditions.get(q).conditions if conditions.get(q) else []))},
    }
    comparisons: dict[str, Any] = {}
    for a, b in (("stage1", "holistic"), ("holistic", "per_condition")):
        if a in named and b in named:
            for sub, qs in subsets.items():
                if not qs:
                    continue
                pa = {q: v for q, v in named[a]["_ap10_fused"].items() if q in qs}
                pb = {q: v for q, v in named[b]["_ap10_fused"].items() if q in qs}
                comparisons[f"{b}_vs_{a}/{sub}"] = paired_delta(pa, pb, groups).to_dict()

    fusion_check: dict[str, Any] = {}
    if "holistic" in named and "per_condition" in named:
        h, p = named["holistic"], named["per_condition"]
        hurt = sorted(
            q for q in qrels
            if p["_ap10_only"][q] > h["_ap10_only"][q] + 1e-9 and p["_ap10_fused"][q] < h["_ap10_fused"][q] - 1e-9
        )
        fusion_check = {
            "verifier_better_but_fused_worse": len(hurt),
            "examples": hurt[:10],
            "note": "If this is large, revisit the fusion weight before judging per-condition scoring.",
        }

    report = {
        "pool_id": pool_id,
        "label_source": label_source,
        "subset": args.subset,
        "ap_denominator": denom,
        "n_queries": len(qrels),
        "excluded_not_fully_scored": excluded,
        "n_groups": len(set(groups.values())) if groups else len(qrels),
        "n_pairs": len(pairs),
        "subset_sizes": {k: len(v) for k, v in subsets.items()},
        "fusion": fusion_cfg,
        "coverage": coverage,
        "results": [_strip(r) for r in results],
        "comparisons_ap10_fused": comparisons,
        "fusion_check": fusion_check,
        "sweep": [_strip(r) for r in sweep],
        "debug_fallback_models": bool(model_fb),
        "partial_caches": partial_caches,
        "conditions_source": conditions_source,
        "query_ids_manifest": str(args.query_ids) if args.query_ids else None,
        "inputs": {
            "config": str(args.config),
            "config_sha256": file_sha256(args.config),
            "shortlist_sha256": file_sha256(args.shortlist),
            "verifier_sha256": {p.name: file_sha256(p) for p in args.verifier},
            "conditions_sha256": file_sha256(args.conditions) if args.conditions else None,
            "labels_sha256": file_sha256(args.labels) if args.labels else None,
            "query_ids_sha256": file_sha256(args.query_ids) if args.query_ids else None,
        },
        "provenance": provenance,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "verifier_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [f"# Verifier report — pool `{pool_id}` ({args.subset})", ""]
    if model_fb:
        md += ["> **DEBUG: điểm từ model dự phòng, không dùng để kết luận.**", ""]
    if conditions_source == "gold":
        md += ["> **Chẩn đoán: điều kiện do người gán nhãn viết (gold). Không dùng để chọn cấu hình.**", ""]
    if partial_caches:
        md += [f"> Cache chưa đủ (lượt đo thử): {', '.join(partial_caches)}.", ""]
    md += [
        *([f"> {excluded} query chưa được chấm đủ pool nên bị loại khỏi phép so.", ""] if excluded else []),
        f"- Nhãn: `{label_source}` · {len(qrels)} query · {report['n_groups']} nhóm · {len(pairs)} cặp đúng đủ / gần đúng",
        f"- Tập con: " + ", ".join(f"{k} = {v}" for k, v in report["subset_sizes"].items()),
        "",
        *_md_table(results),
        "",
        "## ΔAP@10 sau trộn (b − a), CI 95% bootstrap theo nhóm",
        "",
        "| So sánh / tập con | a | b | Δ | CI 95% | Tốt hơn / kém hơn / bằng |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for k, c in comparisons.items():
        ci = "—" if c["ci95"][0] is None else f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
        md.append(f"| {k} | {c['mean_a']:.4f} | {c['mean_b']:.4f} | {c['delta_b_minus_a']:+.4f} | {ci} | "
                  f"{c['improved']} / {c['worse']} / {c['same']} |")
    for s in ("holistic", "per_condition"):
        if s in named:
            c = named[s]["cost"]
            md += ["", f"- Chi phí `{s}`: {c['calls_per_query']} lượt gọi/query, {c['score_ms_per_query']} ms/query "
                   f"(P95 {c['p95_score_ms_per_query']} ms), fallback {c['fallback_queries']} query ({c['fallback_share']:.1%})"]
    if fusion_check:
        md += ["", f"- Verifier tốt hơn nhưng sau trộn kém hơn: **{fusion_check['verifier_better_but_fused_worse']}** query"]
    if sweep:
        md += ["", "## Quét cách gộp (chỉ tune)", "", *_md_table(sweep[:8])]
    (args.out_dir / "verifier_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[eval_verifier] report -> {args.out_dir}")
    return args.out_dir


if __name__ == "__main__":
    main()
