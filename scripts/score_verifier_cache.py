"""CLI Script: score a locked shortlist with the verifier and write the verifier cache.

GPU step of the verifier comparison (H2). For every query of the shortlist it
scores the WHOLE pool (<= 50 candidates), so the gate owner can replay any depth
and `scripts/eval_verifier.py` can compare scoring methods on the same pool:

- holistic:      one reranker call per candidate with the full query (current pipeline)
- per_condition: the holistic call plus one call per condition of the automatic
                 split; ambiguous queries (or queries absent from the conditions
                 file) fall back to the holistic score (`fallback: true`).

Outputs `<out-dir>/verifier__<batch>_<scoring>[_shardI-of-N].jsonl` + `.meta.json`
(schema v1, docs/handoff/handoff-schemas.md). Re-running resumes: complete
queries already in the file are kept, a partial last query is rescored.

Full-pool scoring is a tuning tool: PinPoint is refused (DR-02). Strict by default:
a missing reranker raises FallbackModelError; `--allow-fallback` is for CPU smoke
tests only and marks every row `model_fallback: true`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.handoff import (
    ConditionSet,
    HandoffError,
    ShortlistEntry,
    VerifierScore,
    ambiguous,
    check_meta,
    file_sha256,
    guard_tuning_images,
    guard_tuning_paths,
    manifest_id,
    meta_path,
    read_conditions,
    read_shortlist,
    shortlist_image_ids,
    to_json_line,
    write_meta,
)
from src.evaluation.profiler import SystemProfiler
from src.evaluation.verifier_eval import build_normalizer
from src.models.condition_verifier import (
    ConditionVerifier,
    aggregate,
    uncertain_ids,
    verifier_fingerprint,
)
from src.models.param_auditor import PipelineComplianceAuditor
from src.pipeline.cir_pipeline import (
    FallbackModelError,
    build_reranker,
    register_reranker,
    reranker_fallbacks,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score a shortlist: holistic and/or per-condition verifier cache.")
    p.add_argument("--config", required=True)
    p.add_argument("--shortlist", type=Path, required=True)
    p.add_argument("--conditions", type=Path, default=None, help="Condition-split file (schema v1).")
    p.add_argument("--data-dir", required=True, help="CIRR or unified dev dataset dir (image paths).")
    p.add_argument("--split", default="val")
    p.add_argument("--scoring", choices=["holistic", "per_condition", "both"], default="both")
    p.add_argument("--batch", required=True, help="Batch prefix, e.g. phuc_a0_tune_b01.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shard", default="0/1", help="'i/n': score every n-th query starting at i.")
    p.add_argument("--limit", type=int, default=None, help="Only the first N queries of the shard (timing probe).")
    p.add_argument("--allow-fallback", action="store_true", help="Debug only: CPU stand-in reranker.")
    p.add_argument("--gold-diagnostic", action="store_true",
                   help="Accept annotator-written (gold) conditions: dev diagnostic only, never for selection.")
    return p.parse_args(argv)


def _parse_shard(spec: str) -> tuple[int, int]:
    try:
        i, n = (int(v) for v in spec.split("/"))
    except ValueError:
        raise SystemExit(f"--shard must be 'i/n', got {spec!r}") from None
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f"--shard {spec}: need 0 <= i < n")
    return i, n


def _guard_paths(args: argparse.Namespace) -> None:
    # Full-pool scores drive tuning decisions: same rule as training data (DR-02).
    # Layers 1-2 run before any input is read; layer 3 runs once the image ids are known.
    guard_tuning_paths("verifier-tuning", [args.data_dir, args.shortlist, args.conditions])


def _guard_content(shortlist: dict[str, ShortlistEntry], corpus_ids: set[str]) -> None:
    guard_tuning_images("verifier-tuning", shortlist_image_ids(shortlist) | corpus_ids)
    for e in shortlist.values():
        if "pinpoint" in e.gallery_id.lower():
            raise SystemExit("A PinPoint shortlist cannot be scored for tuning (DR-02).")


def _resume(path: Path, expected: dict[str, int]) -> set[str]:
    """Keep complete queries already in `path`; drop a partial tail. Returns done query ids."""
    if not path.exists():
        return set()
    rows: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                qid = json.loads(line)["query_id"]
            except (ValueError, KeyError):
                break  # interrupted write: everything after is rescored
            rows.setdefault(qid, []).append(line if line.endswith("\n") else line + "\n")
    done = {q for q, lines in rows.items() if len(lines) == expected.get(q, -1)}
    with path.open("w", encoding="utf-8") as fh:
        for q in rows:
            if q in done:
                fh.writelines(rows[q])
    return done


def main(argv: list[str] | None = None) -> list[Path]:
    args = _parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    shard_i, shard_n = _parse_shard(args.shard)
    _guard_paths(args)
    try:
        shortlist_meta = check_meta(args.shortlist)
        shortlist = read_shortlist(args.shortlist)
        conditions: dict[str, ConditionSet] = {}
        conditions_meta: dict[str, Any] | None = None
        if args.conditions is not None:
            conditions_meta = check_meta(args.conditions)
            conditions = read_conditions(args.conditions, shortlist)
    except HandoffError as exc:
        raise SystemExit(f"Invalid hand-off file: {exc}") from exc
    sources = sorted({cs.source for cs in conditions.values()})
    if "gold" in sources and not args.gold_diagnostic:
        raise SystemExit(
            "The conditions file holds annotator-written (gold) conditions. They may only be scored as a "
            "dev diagnostic (--gold-diagnostic), never to select the configuration (CR-04)."
        )
    conditions_source = "+".join(sources) if sources else None

    ds = CIRRDataset(args.data_dir, split=args.split)
    path_of = {item.image_id: item.image_path for item in ds.corpus}
    for q in ds.queries:
        for rid, rpath in zip(q.reference_ids, q.reference_paths):
            path_of.setdefault(rid, rpath)
    _guard_content(shortlist, set(path_of))
    qids = sorted(shortlist)
    qids = [q for k, q in enumerate(qids) if k % shard_n == shard_i]
    shard_qids = set(qids)
    if args.limit is not None:
        qids = qids[: args.limit]
    missing = sorted(
        {i for q in qids for i in [*shortlist[q].reference_ids, *(c.id for c in shortlist[q].candidates)]}
        - set(path_of)
    )
    if missing:
        raise SystemExit(f"{len(missing)} image ids have no path in {args.data_dir}, e.g. {missing[:3]}")

    t_load = time.perf_counter()
    reranker = build_reranker(cfg, allow_fallback=args.allow_fallback)
    model_load_ms = (time.perf_counter() - t_load) * 1000.0
    fallbacks = reranker_fallbacks(reranker)
    if fallbacks and not args.allow_fallback:
        raise FallbackModelError("Strict mode: " + "; ".join(fallbacks))
    auditor = PipelineComplianceAuditor(max_budget=int(cfg.get("project", {}).get("max_parameter_budget", 4_000_000_000)))
    register_reranker(auditor, reranker, cfg)
    auditor.verify_all()  # license + <= 4B budget, as AutonomousCIRPipeline does
    verifier = ConditionVerifier(reranker, cfg)
    normalizer = build_normalizer(cfg)
    model_label = reranker.model_name + (" (FALLBACK: lightweight_local_reranker)" if fallbacks else "")

    scorings = ["holistic", "per_condition"] if args.scoring == "both" else [args.scoring]
    shard_tag = "" if shard_n == 1 else f"_shard{shard_i}-of-{shard_n}"
    fb_tag = "_FALLBACK" if fallbacks else ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outs = {s: args.out_dir / f"verifier__{args.batch}_{s}{shard_tag}{fb_tag}.jsonl" for s in scorings}
    config_ids = {s: verifier_fingerprint(cfg, s) for s in scorings}
    shortlist_sha = file_sha256(args.shortlist)
    conditions_sha = file_sha256(args.conditions) if args.conditions else None
    for s, path in outs.items():
        mp = meta_path(path)
        if path.exists() and not mp.exists():
            raise SystemExit(f"{path.name} exists without its meta (not written by this script); delete it.")
        if mp.exists():
            old = json.loads(mp.read_text(encoding="utf-8"))
            if (old.get("config_id"), old.get("shortlist_sha256"), old.get("conditions_sha256")) != (
                config_ids[s], shortlist_sha, conditions_sha
            ):
                raise SystemExit(f"{path.name} was scored with another config, shortlist or conditions; use a new --batch.")
    expected = {q: len(shortlist[q].candidates) for q in qids}
    done = {s: _resume(p, expected) for s, p in outs.items()}
    for s, path in outs.items():
        # Written before scoring, so an interrupted run cannot be resumed with other inputs.
        path.touch()
        write_meta(path, sum(1 for _ in path.open(encoding="utf-8")), kind="verifier", in_progress=True,
                   complete=False, config_id=config_ids[s], shortlist_sha256=shortlist_sha,
                   conditions_sha256=conditions_sha)

    agg = verifier.aggregation
    profiler = SystemProfiler()
    profiler.start_session()
    stats = {"queries": 0, "fallback_queries": 0, "calls": 0, "pairs": 0}
    handles = {s: p.open("a", encoding="utf-8") for s, p in outs.items()}
    try:
        for n_q, qid in enumerate(qids, start=1):
            todo = [s for s in scorings if qid not in done[s]]
            entry = shortlist[qid]
            if not todo or not entry.candidates:
                continue
            cand_ids = [c.id for c in entry.candidates]
            cand_paths = [path_of[c] for c in cand_ids]
            ref_paths = [path_of[r] for r in entry.reference_ids]
            norm = normalizer.normalize(entry.modification_text)
            text, removed = norm.canonical_text, list(norm.removed_concepts)

            t0 = time.perf_counter()
            holistic = verifier.score_holistic(ref_paths, text, cand_paths, removed_concepts=removed)
            hol_ms = (time.perf_counter() - t0) * 1000.0
            n = len(cand_ids)
            q_ms = hol_ms
            calls = n

            cs = conditions.get(qid) or ambiguous(qid, "no_conditions_file" if not conditions else "missing_in_conditions_file")
            cond_scores: dict[str, Any] = {}
            cond_ms = 0.0
            if "per_condition" in todo and cs.status == "ok":
                t1 = time.perf_counter()
                cond_scores = verifier.score_conditions(
                    cs, dict(zip(entry.reference_ids, ref_paths)), cand_paths
                )
                cond_ms = (time.perf_counter() - t1) * 1000.0
                q_ms += cond_ms
                calls += n * len(cs.conditions)

            for s in todo:
                lines = []
                for i, c in enumerate(entry.candidates):
                    h = float(holistic[i])
                    if s == "holistic":
                        row = VerifierScore(
                            batch_id=f"{args.batch}_holistic", pool_id=entry.pool_id, query_id=qid,
                            candidate_id=c.id, stage1_rank=c.rank, scoring="holistic", score=h,
                            model=model_label, config_id=config_ids[s], n_calls=1,
                            score_ms=round(hol_ms / n, 3), holistic_score=h, model_fallback=bool(fallbacks),
                        )
                    elif cs.status != "ok":
                        row = VerifierScore(
                            batch_id=f"{args.batch}_per_condition", pool_id=entry.pool_id, query_id=qid,
                            candidate_id=c.id, stage1_rank=c.rank, scoring="per_condition", score=h,
                            model=model_label, config_id=config_ids[s], n_calls=1,
                            score_ms=round(hol_ms / n, 3), fallback=True, holistic_score=h,
                            conditions_ref=cs.conditions_ref, model_fallback=bool(fallbacks),
                        )
                    else:
                        sat = {cid: round(float(v[i]), 6) for cid, v in cond_scores.items()}
                        row = VerifierScore(
                            batch_id=f"{args.batch}_per_condition", pool_id=entry.pool_id, query_id=qid,
                            candidate_id=c.id, stage1_rank=c.rank, scoring="per_condition",
                            score=round(aggregate(sat, cs.conditions, h, agg), 6),
                            model=model_label, config_id=config_ids[s],
                            n_calls=(1 if agg.include_holistic else 0) + len(cs.conditions),
                            score_ms=round(((hol_ms if agg.include_holistic else 0.0) + cond_ms) / n, 3),
                            holistic_score=h, condition_scores=sat,
                            uncertain_conds=uncertain_ids(sat, agg.uncertainty_band),
                            aggregation=agg.name, conditions_ref=cs.conditions_ref,
                            model_fallback=bool(fallbacks),
                        )
                    row.validate()
                    lines.append(to_json_line(row))
                handles[s].write("".join(lines))  # one write per query: resume stays query-atomic
                handles[s].flush()
            stats["queries"] += 1
            # Only per-condition rows fall back (to holistic); a holistic-only run has none.
            stats["fallback_queries"] += int("per_condition" in handles and cs.status != "ok")
            stats["calls"] += calls
            stats["pairs"] += n
            profiler.record_query(q_ms, n)
            if n_q % 10 == 0 or n_q == len(qids):
                rate = stats["calls"] / max(1e-9, sum(profiler.latencies_ms) / 1000.0)
                print(f"[verifier] {n_q}/{len(qids)} queries, {stats['calls']} calls, {rate:.2f} calls/s", flush=True)
    finally:
        for fh in handles.values():
            fh.close()

    perf = profiler.end_session()
    for s, path in outs.items():
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        scored_q = {r["query_id"] for r in rows}
        write_meta(
            path,
            len(rows),
            kind="verifier",
            batch_id=f"{args.batch}_{s}",
            pool_id=next(iter(shortlist.values())).pool_id if shortlist else None,
            scoring=s,
            config_id=config_ids[s],
            config_path=str(args.config),
            config_sha256=file_sha256(args.config),
            model=model_label,
            fallback_components=fallbacks,
            audit_components=auditor.to_dict()["components"],
            aggregation_default=agg.name if s == "per_condition" else None,
            shortlist_file=args.shortlist.name,
            shortlist_sha256=shortlist_sha,
            shortlist_manifest_id=shortlist_meta.get("manifest_id"),
            conditions_file=args.conditions.name if args.conditions else None,
            conditions_sha256=conditions_sha,
            conditions_meta=conditions_meta,
            conditions_source=conditions_source,
            in_progress=False,
            shard=args.shard,
            limit=args.limit,
            n_queries=len(scored_q),
            complete=scored_q >= shard_qids,  # False for a --limit probe
            scored_query_manifest_id=manifest_id(scored_q),
            reranker_settings={
                k: (cfg.get("reranker", {}) or {}).get(k)
                for k in ("dtype", "batch_size", "min_pixels", "max_pixels")
            },
            hardware=SystemProfiler.get_hardware_info(),
            model_load_ms=round(model_load_ms, 1),
            # HF revisions of the weights, set by the offline Kaggle kernel (None: hub `main` at load time).
            model_revisions=json.loads(os.environ["CS419_MODEL_REVISIONS"])
            if os.environ.get("CS419_MODEL_REVISIONS") else None,
            session_this_run=perf,
            session_stats_this_run=stats,
        )
        print(f"[verifier] {s}: {len(rows)} rows ({len(scored_q)} queries) -> {path}")
    return list(outs.values())


if __name__ == "__main__":
    main()
