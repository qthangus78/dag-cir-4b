"""CLI Script: offline grid search of the fusion weights and rerank-gate thresholds.

For every grid point it replays the gate + fusion that `run_retrieval.py
--phase fuse` applies (`gate_decision`, `fuse_record` in
`src/pipeline/stages.py`) on a verified two-phase cache, so a row here is the
ranking `--phase fuse` would export with those values. It needs
`--phase stage1` and `--phase rerank --score-full-pool` (then any gate can be
replayed). No model is loaded and nothing is exported: freeze the chosen values
in a new config, then produce the logged result with `--phase fuse`.

Tuning uses CIRR labels only: a PinPoint cache is refused (REQ DR-02).

The grid is chosen on the same queries it is scored on, so the best row is
optimistic. The summary therefore adds a 2-fold estimate (choose on one half of
the queries, score on the other half) and a paired bootstrap 95% CI of the gain
over stage 1 alone.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import itertools
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_retrieval import (
    _load_cfg,
    _load_cirr_guarded,
    _load_verified_scores,
    _parse_shard,
    _read_stage1,
    _select_query_ids,
    _work_dir,
    _write_json,
)
from src.data.schemas import DatasetSplitGuard
from src.evaluation.metrics import average_precision_at_k, recall_at_k
from src.models.reranker import AdaptiveRerankGate
from src.pipeline.cir_pipeline import FallbackModelError
from src.pipeline.stages import Stage1Record, fuse_record, gate_decision

KS = (1, 5, 10, 25, 50)
METRICS = [f"Recall@{k}" for k in KS] + [f"mAP@{k}" for k in KS]


@dataclass(frozen=True, slots=True)
class Setting:
    alpha: float
    tail_prior: float
    margin: float
    entropy: float
    min_k: int


def _floats(spec: str) -> list[float]:
    return [float(v) for v in spec.split(",") if v.strip()]  # "inf" allowed


def _ints(spec: str) -> list[int]:
    return [int(v) for v in spec.split(",") if v.strip()]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline sweep of fusion alpha and rerank-gate thresholds.")
    p.add_argument("--config", required=True, help="Config of the cached run (fingerprints must match).")
    p.add_argument("--data-dir", required=True, help="CIRR root (labels).")
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--output-dir", required=True, help="Output dir of the two-phase run.")
    p.add_argument("--work-dir", default=None, help="Two-phase cache dir (default: <output-dir>/work).")
    p.add_argument("--sweep-dir", default=None, help="Where to write the table (default: <output-dir>/sweep).")
    p.add_argument("--shard", default="0/1", help="'i/n': the query subset scored by --phase rerank.")
    p.add_argument("--query-ids", type=Path, help="CIRR val tune query IDs as a JSON array, before sharding.")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N queries of the shard (e.g. the part an unfinished rerank run has scored).",
    )
    p.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.68,0.7,0.8,0.9,1.0")
    p.add_argument("--tail-priors", default="0,0.35,0.7,1.0")
    # Defaults span the observed range on CIRR val with BGE-VL-large (top1-top5 margin
    # p10-p90 ~0.015-0.10; top-50 entropy p10-p90 ~3.3-3.88, max ln 50 = 3.91).
    # margin inf: every query takes max_rerank_k; margin 0 + entropy inf: every query
    # takes min_rerank_k (negation cues still force max_rerank_k).
    p.add_argument("--margins", default="0,0.015,0.025,0.04,0.065,0.1,inf")
    p.add_argument("--entropies", default="3.3,3.45,3.6,3.75,3.85,inf")
    p.add_argument("--min-ks", default="5,10,15,25")
    p.add_argument("--objective", default="mAP@10", choices=METRICS)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--show", type=int, default=12, help="Rows of the Pareto front to print.")
    p.add_argument("--allow-fallback", action="store_true", help="Debug only: accept fallback reranker scores.")
    return p.parse_args(argv)


def _query_metrics(ranked: list[str], positives: set[str]) -> np.ndarray:
    return np.array(
        [recall_at_k(ranked, positives, k) for k in KS]
        + [average_precision_at_k(ranked, positives, k) for k in KS],
        dtype=np.float64,
    )


class _Replayer:
    """Per-query metrics of `fuse_record` for a (k, alpha, tail) triple, memoized."""

    def __init__(
        self,
        records: list[Stage1Record],
        scores: dict[str, dict[str, float]],
        positives: list[set[str]],
        fusion_cfg: dict[str, Any],
        k_final: int,
    ) -> None:
        self.records = records
        self.scores = scores
        self.positives = positives
        self.fusion_cfg = fusion_cfg
        self.k_final = k_final
        self._memo: dict[tuple[int, int, float, float | None], np.ndarray] = {}

    def query(self, qi: int, k: int, alpha: float, tail: float) -> np.ndarray:
        rec = self.records[qi]
        tail_key = tail if k < len(rec.candidate_ids) else None  # tail unused when all are reranked
        key = (qi, k, alpha, tail_key)
        if key not in self._memo:
            have = self.scores.get(rec.query_id, {})
            probs = {c: have[c] for c in rec.candidate_ids[:k]}
            cfg = {**self.fusion_cfg, "rerank_weight_alpha": alpha, "tail_prior_scale": tail}
            ranked = [c.image_id for c in fuse_record(rec, probs, cfg, self.k_final)]
            self._memo[key] = _query_metrics(ranked, self.positives[qi])
        return self._memo[key]

    def matrix(self, ks: np.ndarray, alpha: float, tail: float) -> np.ndarray:
        return np.stack([self.query(qi, int(k), alpha, tail) for qi, k in enumerate(ks)])


def _gate_ks(records: list[Stage1Record], base_gate: dict[str, Any], margin: float, entropy: float, min_k: int) -> np.ndarray:
    gate = AdaptiveRerankGate(
        min_rerank_k=min_k,
        max_rerank_k=int(base_gate["max_rerank_k"]),
        margin_threshold=margin,
        entropy_threshold=entropy,
    )
    return np.array([gate_decision(rec, gate, True)[0] for rec in records], dtype=np.int64)


def _bootstrap_ci(delta: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _setting_dict(s: Setting) -> dict[str, Any]:
    # JSON has no Infinity: write "inf" (the CLI parses it back).
    return {k: ("inf" if isinstance(v, float) and np.isinf(v) else v) for k, v in asdict(s).items()}


def _row(s: Setting, mean_k: float, est_ms: float, means: np.ndarray) -> dict[str, Any]:
    return {
        **_setting_dict(s),
        "mean_rerank_k": round(mean_k, 3),
        "est_latency_ms": round(est_ms, 1),
        **{m: round(float(v), 5) for m, v in zip(METRICS, means)},
    }


SHOWN = ["alpha", "tail_prior", "margin", "entropy", "min_k", "mean_rerank_k", "est_latency_ms",
         "Recall@1", "Recall@5", "Recall@10", "Recall@50", "mAP@10"]


def _table(rows: list[dict[str, Any]], objective: str) -> str:
    cols = SHOWN + ([objective] if objective not in SHOWN else [])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = _parse_args(argv)
    cfg = _load_cfg(args.config)
    work = _work_dir(args)
    meta1, records = _read_stage1(work, cfg)
    if meta1["dataset_type"] != "cirr":
        raise SystemExit("Tuning uses CIRR labels only; this cache is not a CIRR run (DR-02).")
    run_id = meta1["stage1_run_id"]
    reranker_cfg = cfg["reranker"]
    base_gate = reranker_cfg["adaptive_gate"]
    if not reranker_cfg.get("enabled", True) or not base_gate.get("enabled", True):
        raise SystemExit(
            "sweep_fusion.py tunes the reranker fusion and gate: --config needs reranker.enabled "
            "and reranker.adaptive_gate.enabled true (a disabled gate = --margins inf with "
            "max_rerank_k = stage1_pool_size)."
        )

    # The labels drive a choice of settings: both guard layers, on the data read now and
    # on the folder the stage-1 run read (REQ DR-02).
    stage1_data_dir = (meta1.get("run_config") or {}).get("data_dir")
    if stage1_data_dir:
        DatasetSplitGuard.assert_trainable("CIRR", stage1_data_dir)
    ds = _load_cirr_guarded(args.data_dir, args.split)
    if [q.query_id for q in ds.queries] != [r.query_id for r in records]:
        raise SystemExit("stage1.jsonl does not match the dataset's queries (wrong --data-dir/--split?).")
    records, selection_sha = _select_query_ids(records, args.query_ids, meta1)
    shard_i, shard_n = _parse_shard(args.shard)
    records = [r for i, r in enumerate(records) if i % shard_n == shard_i]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be >= 1.")
        records = records[: args.limit]

    _, scores, ms_per_cand, by_fallback = _load_verified_scores(work, cfg, run_id)
    if any(by_fallback.get(r.query_id) for r in records) and not args.allow_fallback:
        raise FallbackModelError("Cached scores come from a fallback reranker; refusing to tune on them.")
    missing = [r.query_id for r in records if any(c not in scores.get(r.query_id, {}) for c in r.candidate_ids)]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(records)} queries lack scores for their whole stage-1 pool "
            f"(e.g. {missing[:3]}). Run --phase rerank --score-full-pool --shard {args.shard}."
        )

    positives = [ds.qrels[r.query_id].positive_ids if r.query_id in ds.qrels else set() for r in records]
    labelled = np.array([bool(p) for p in positives])
    if not labelled.any():
        raise SystemExit("No labelled queries in this subset.")
    fusion_cfg = dict(cfg["fusion"])
    k_final = max(1, min(50, int(meta1["top_k"])))
    obj = METRICS.index(args.objective)
    stage1_ms = np.array([r.stage1_ms for r in records])
    ms_cand = np.array([ms_per_cand.get(r.query_id, 0.0) for r in records])

    rep = _Replayer(records, scores, positives, fusion_cfg, k_final)

    # Stage 1 alone (reranker off): the config's fusion with no P(yes), as --phase fuse runs it.
    # The config's own values are read as required keys: no second copy of the defaults.
    base_alpha = float(fusion_cfg["rerank_weight_alpha"])
    base_tail = float(fusion_cfg["tail_prior_scale"])
    zeros = np.zeros(len(records), dtype=np.int64)
    baseline = rep.matrix(zeros, base_alpha, base_tail)[labelled]

    config_setting = Setting(
        base_alpha,
        base_tail,
        float(base_gate["margin_threshold"]),
        float(base_gate["entropy_threshold"]),
        int(base_gate["min_rerank_k"]),
    )
    grid = [
        Setting(a, t, m, e, k)
        for m, e, k in itertools.product(_floats(args.margins), _floats(args.entropies), _ints(args.min_ks))
        for a, t in itertools.product(_floats(args.alphas), _floats(args.tail_priors))
    ]
    if config_setting not in grid:
        grid.append(config_setting)

    gate_cache: dict[tuple[float, float, int], np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    per_query_obj: list[np.ndarray] = []
    for s in grid:
        gk = (s.margin, s.entropy, s.min_k)
        if gk not in gate_cache:
            gate_cache[gk] = _gate_ks(records, base_gate, *gk)
        ks = gate_cache[gk]
        mat = rep.matrix(ks, s.alpha, s.tail_prior)[labelled]
        est_ms = float(np.mean(stage1_ms + ks * ms_cand))
        rows.append(_row(s, float(np.mean(ks)), est_ms, mat.mean(axis=0)))
        per_query_obj.append(mat[:, obj])
    obj_matrix = np.stack(per_query_obj)  # settings x labelled queries

    def best_index(cols: np.ndarray) -> int:
        means = obj_matrix[:, cols].mean(axis=1)
        mean_k = np.array([r["mean_rerank_k"] for r in rows])
        # Highest objective; ties go to the cheaper gate.
        return int(np.lexsort((mean_k, -means))[0])

    all_cols = np.arange(obj_matrix.shape[1])
    best = best_index(all_cols)
    cfg_idx = grid.index(config_setting)

    # 2-fold: choose on one half of the queries, score on the other.
    folds = []
    for f in (0, 1):
        tune, held = all_cols[all_cols % 2 == f], all_cols[all_cols % 2 != f]
        b = best_index(tune)
        folds.append(
            {
                "chosen": _setting_dict(grid[b]),
                "tune_objective": round(float(obj_matrix[b, tune].mean()), 5),
                "held_out_objective": round(float(obj_matrix[b, held].mean()), 5),
                "held_out_baseline": round(float(baseline[held, obj].mean()), 5),
            }
        )

    seed = int(cfg.get("project", {}).get("seed", 42))

    def versus_baseline(i: int) -> dict[str, Any]:
        delta = obj_matrix[i] - baseline[:, obj]
        lo, hi = _bootstrap_ci(delta, args.bootstrap, seed)
        mat = rep.matrix(gate_cache[(grid[i].margin, grid[i].entropy, grid[i].min_k)], grid[i].alpha, grid[i].tail_prior)[labelled]
        r1 = METRICS.index("Recall@1")
        return {
            "delta_objective": round(float(delta.mean()), 5),
            "bootstrap_95ci": [round(lo, 5), round(hi, 5)],
            "rank1_gained": int(np.sum((mat[:, r1] == 1) & (baseline[:, r1] == 0))),
            "rank1_lost": int(np.sum((mat[:, r1] == 0) & (baseline[:, r1] == 1))),
        }

    # Pareto front: cheapest gate first, keep a row only if it beats every cheaper one.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["mean_rerank_k"], -rows[i][args.objective]))
    front: list[int] = []
    for i in order:
        if not front or rows[i][args.objective] > rows[front[-1]][args.objective]:
            front.append(i)

    sweep_dir = Path(args.sweep_dir) if args.sweep_dir else Path(args.output_dir) / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sweep_dir / "fusion_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "config_path": str(args.config),
        "stage1_run_id": run_id,
        "shard": f"{shard_i}/{shard_n}",
        **({"query_ids_sha256": selection_sha} if selection_sha else {}),
        "limit": args.limit,
        "num_queries": len(records),
        "num_labelled": int(labelled.sum()),
        "objective": args.objective,
        "grid_size": len(grid),
        "stage1_only": {m: round(float(v), 5) for m, v in zip(METRICS, baseline.mean(axis=0))},
        "config_row": rows[cfg_idx],
        "config_vs_stage1": versus_baseline(cfg_idx),
        "best_row": rows[best],
        "best_vs_stage1": versus_baseline(best),
        "two_fold": folds,
        "two_fold_held_out_mean": round(float(np.mean([f["held_out_objective"] for f in folds])), 5),
        "pareto_front": [rows[i] for i in front],
        "latency_note": "est_latency_ms = stage-1 ms + gate-selected candidates x measured reranker "
        "ms/candidate of that query (same estimate as --phase fuse).",
    }
    _write_json(sweep_dir / "fusion_sweep_summary.json", summary)

    s1 = summary["stage1_only"]
    print(f"\n=== Sweep: {len(grid)} settings, {int(labelled.sum())} labelled queries (shard {args.shard}) ===")
    print("Stage 1 only: " + ", ".join(f"{m}={s1[m]}" for m in ("Recall@1", "Recall@5", "Recall@10", "Recall@50", "mAP@10")))
    print(f"\nConfig values ({args.config}):\n{_table([rows[cfg_idx]], args.objective)}")
    print(f"  vs stage 1: {summary['config_vs_stage1']}")
    print(f"\nBest by {args.objective} (in-sample, optimistic):\n{_table([rows[best]], args.objective)}")
    print(f"  vs stage 1: {summary['best_vs_stage1']}")
    print(f"\n2-fold (choose on half, score on the other): held-out {args.objective} = "
          f"{summary['two_fold_held_out_mean']}")
    for f in folds:
        print(f"  {f}")
    print(f"\nPareto front (mean reranked candidates vs {args.objective}), last {args.show}, cheapest first:")
    print(_table([rows[i] for i in front[-args.show:]], args.objective))
    print(f"\n[Done] {csv_path}\n[Done] {sweep_dir / 'fusion_sweep_summary.json'}")
    return summary


if __name__ == "__main__":
    main()
