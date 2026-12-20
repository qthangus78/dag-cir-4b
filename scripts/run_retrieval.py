"""CLI Script: Autonomous CIR Inference, Evaluation & Codabench Submission Export.

One-pass (default, `--phase all`): loads every model and runs the full pipeline.

Two-phase (for small GPUs, resumable runs and offline tuning), same ranking:
  1. `--phase stage1`  backbone + DAG head + index only; writes
                       <work-dir>/stage1.jsonl and stage1_meta.json, then exits
                       (frees the GPU before the reranker is loaded).
  2. `--phase rerank`  reranker only; appends P(yes) to
                       <work-dir>/rerank_scores.<shard>.jsonl. Re-running resumes:
                       pairs already scored for THIS stage-1 run are skipped.
                       `--shard i/n` splits the queries across processes/GPUs.
                       `--score-full-pool` scores the whole stage-1 pool so gate
                       settings can be tuned offline (CIRR only, never PinPoint).
  3. `--phase fuse`    model-free: gate + fusion from the cached scores, then
                       export + metrics + diagnostics. Re-run it with different
                       `reranker.adaptive_gate` / `fusion` / `--top-k` values to
                       tune on CIRR val without touching a model.
                       `--shard i/n` here fuses only that shard's queries (to
                       evaluate a rerank run on a fixed CIRR subset); the export
                       is partial and flagged SUBSET_DO_NOT_SUBMIT.
                       `scripts/sweep_fusion.py` grid-searches the same knobs.

Integrity (REQ CR-06): every cached file is tied to the configuration and to the
exact stage-1 run that produced it (config fingerprints + sha256 of
stage1.jsonl), every score line records whether a fallback reranker produced
it, and `fuse` re-hashes the files it reads. A submission therefore always
matches the configuration it is exported with, and fallback scores can never
be exported as valid.

PinPoint labels never drive tuning (REQ DR-02): with `--dataset-type pinpoint`,
`--score-full-pool` is refused and no metric is computed unless
`--final-pinpoint-eval` is passed (post-competition analysis only; recorded in
the diagnostics).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.schemas import DatasetSplitGuard, QueryPrediction
from src.evaluation.metrics import evaluate_predictions, format_metrics_markdown
from src.evaluation.profiler import SystemProfiler
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.shared_qwen import shared_qwen_enabled
from src.pipeline.cir_pipeline import (
    DEFAULT_CONFIG_PATH,
    AutonomousCIRPipeline,
    FallbackModelError,
    build_reranker,
    register_reranker,
    reranker_fallbacks,
    score_record,
)
from src.pipeline.stages import (
    Stage1Record,
    build_gate,
    fuse_record,
    gate_decision,
    rerank_fingerprint,
    stage1_fingerprint,
)
from src.submission.codabench_exporter import export_codabench_submission, read_phase_query_ids

STAGE1_FILE = "stage1.jsonl"
STAGE1_META = "stage1_meta.json"
SCORES_GLOB = "rerank_scores.*.jsonl"
# Codabench result deadline (docs/team-masterplan.md §1). A rule date, not a tunable.
SUBMISSION_DEADLINE = date(2026, 12, 23)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run autonomous CIR retrieval & export.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Pipeline YAML (default: %(default)s).")
    parser.add_argument("--phase", choices=["all", "stage1", "rerank", "fuse"], default="all")
    parser.add_argument("--lora-adapter", type=Path, metavar="DIR",
                        help="Local MERIT PEFT adapter for strict Shared Qwen CIRR evaluation (--phase all).")
    parser.add_argument("--dataset-type", choices=["cirr", "pinpoint"], default="cirr")
    parser.add_argument("--data-dir", default=None, help="Dataset root (all/stage1/fuse).")
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--index-dir", default=None, help="Optional prebuilt index dir.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--submission-queries", type=Path,
        help="Official phase queries.csv. Require its input IDs to match the full CIRR export.",
    )
    parser.add_argument("--work-dir", default=None, help="Two-phase cache dir (default: <output-dir>/work).")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--shard",
        default="0/1",
        help="'i/n' keeps every n-th query from i. rerank: split work across processes; "
        "fuse: evaluate only that subset (CIRR only; the export is not a submission).",
    )
    parser.add_argument(
        "--query-ids", type=Path,
        help="JSON array of query IDs for a CIRR val rerank/fuse subset, applied before sharding.",
    )
    parser.add_argument(
        "--score-full-pool",
        action="store_true",
        help="rerank phase: score the whole stage-1 pool (offline gate tuning on CIRR only).",
    )
    parser.add_argument(
        "--final-pinpoint-eval",
        action="store_true",
        help="Compute metrics on PinPoint labels (post-competition analysis only; never for tuning).",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Debug only: allow local stand-in models when weights are missing. "
        "Output is marked NOT valid for submission.",
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = "outputs/merit_lora_eval" if args.lora_adapter else "outputs/submission"
    if args.lora_adapter is not None:
        if args.phase != "all" or args.dataset_type != "cirr" or args.allow_fallback or args.final_pinpoint_eval:
            parser.error("--lora-adapter requires --phase all and strict CIRR inference")
        if not shared_qwen_enabled(_load_cfg(args.config)):
            parser.error("--lora-adapter requires Shared Qwen")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (args.lora_adapter / name).is_file():
                parser.error(f"Missing LoRA file: {args.lora_adapter / name}")
    if args.phase in ("all", "stage1", "fuse") and not args.data_dir:
        parser.error(f"--data-dir is required for --phase {args.phase}")
    if args.query_ids is not None and (
        args.phase not in ("rerank", "fuse") or args.dataset_type != "cirr" or args.split != "val"
    ):
        parser.error("--query-ids is only supported for CIRR val in --phase rerank or fuse")
    if args.submission_queries is not None and (
        args.phase not in ("all", "fuse") or args.dataset_type != "cirr"
        or args.query_ids is not None or args.shard != "0/1"
    ):
        parser.error("--submission-queries requires a full CIRR run in --phase all or fuse")
    return args


# ---- helpers ----------------------------------------------------------------------
def _load_cfg(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _budget(cfg: dict[str, Any]) -> int:
    return int(cfg.get("project", {}).get("max_parameter_budget", PipelineComplianceAuditor.MAX_BUDGET))


def _load_cirr_guarded(data_dir: str | Path, split: str) -> CIRRDataset:
    """CIRR loaded with both DatasetSplitGuard layers (REQ DR-02).

    A CIRR-typed run is the one whose labels may drive tuning (`--score-full-pool`,
    `fuse --shard`, `scripts/sweep_fusion.py`), so an evaluation-only folder must
    never be read as CIRR, whatever `--dataset-type` says.
    """
    DatasetSplitGuard.assert_trainable("CIRR", data_dir)
    ds = CIRRDataset(data_dir, split=split, for_training=False)
    DatasetSplitGuard.assert_no_eval_overlap(f"CIRR/{split}", (c.image_id for c in ds.corpus))
    return ds


def _load_dataset(args: argparse.Namespace) -> CIRRDataset | PinPointEvalDataset:
    if args.dataset_type == "cirr":
        return _load_cirr_guarded(args.data_dir, args.split)
    return PinPointEvalDataset(args.data_dir, for_training=False)


def _submission_query_ids(queries_csv: Path | None, query_ids: list[str]) -> list[str]:
    if queries_csv is None:
        return query_ids
    phase_ids = read_phase_query_ids(queries_csv)
    if set(phase_ids) != set(query_ids):
        raise SystemExit(
            "Phase input IDs do not match the loaded queries. Use the dataset and split "
            "corresponding to the official queries.csv."
        )
    return phase_ids


# Code that decides the exported ranking; part of the method fingerprint, so editing
# the fusion/gate/normalizer code is a different method, exactly like a config change.
RANKING_CODE = ("src/pipeline", "src/models", "src/indexing", "src/data/query_normalizer.py",
                "src/data/handoff.py", "src/data/pinpoint_dataset.py", "scripts/run_retrieval.py",
                "kaggle/pinpoint_shared_qwen.py")


def _ranking_code_sha() -> str:
    h = hashlib.sha256()
    for entry in RANKING_CODE:
        path = ROOT / entry
        for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            h.update(f.relative_to(ROOT).as_posix().encode("utf-8"))
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))  # same hash on Windows and Linux
    return h.hexdigest()[:16]


def _method_fingerprint(cfg: dict[str, Any], top_k: int) -> str:
    """Everything that decides the exported ranking: models (and checkpoint contents,
    via stage1_fingerprint), prompt, gate, fusion, K, and the ranking code."""
    reranker = cfg.get("reranker", {})
    payload = {
        "stage1": stage1_fingerprint(cfg),
        "rerank": rerank_fingerprint(cfg),
        "reranker_enabled": bool(reranker.get("enabled", True)),
        "adaptive_gate": reranker.get("adaptive_gate", {}),
        "fusion": cfg.get("fusion", {}),
        "top_k": int(top_k),
        "code": _ranking_code_sha(),
    }
    if shared_qwen_enabled(cfg):
        payload["shared_qwen"] = cfg["shared_qwen"]
        payload["condition_scoring"] = cfg.get("condition_scoring", {})
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _final_eval_lock_path() -> Path:
    # Committed with the repo: one lock for the whole team, and deleting it leaves a
    # trace in git. Deliberately NOT tied to CS419_EVAL_REGISTRY (tests patch this).
    return ROOT / "docs" / "submissions" / "final_pinpoint_eval_lock.json"


def _locks_in_git_history() -> list[dict[str, Any]]:
    """Every version of the lock ever committed on any ref (branches, tags, remotes).

    Checking out an older commit that predates the lock must not reopen PinPoint
    scoring for a second method (DR-02): the claim is read from git history too.
    """
    import subprocess

    rel = _final_eval_lock_path().relative_to(ROOT).as_posix()

    def _git(*cmd: str) -> str | None:
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True,
                                  timeout=30, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None

    commits = _git("log", "--all", "--format=%H", "--", rel)
    if commits is None:  # fail closed: an unreadable history must not reopen PinPoint scoring
        raise SystemExit("Could not read the PinPoint lock history from git (DR-02). Fix git, then retry.")
    locks = []
    for commit in commits.split():
        blob = _git("show", f"{commit}:{rel}")  # fails on the commit that deleted the file
        if blob:
            try:
                locks.append(json.loads(blob))
            except json.JSONDecodeError:
                continue
    return locks


def _check_final_pinpoint_eval(
    cfg: dict[str, Any],
    top_k: int,
    config_path: str,
    today: date | None = None,
    git_dirty: bool | None = None,
) -> dict[str, Any]:
    """PinPoint labels may be scored for ONE method until the submission deadline.

    Scoring a second method before the deadline would turn `--final-pinpoint-eval`
    into a tuning loop on PinPoint (REQ DR-02). Checked at the START of a phase
    (refuses before any long run); the claim is written by `_record_final_pinpoint_eval`
    only after the run succeeded, so a crashed or mistaken run locks nothing. The same
    method may be re-scored. After the deadline every method may be scored for the
    report's analysis (EV-03).
    """
    today = today or date.today()
    fingerprint = _method_fingerprint(cfg, top_k)
    lock_path = _final_eval_lock_path()
    lock = _read_json(lock_path) if lock_path.exists() else None
    after = today > SUBMISSION_DEADLINE
    info = {
        "method_fingerprint": fingerprint,
        "config_path": str(config_path),
        "locked_method": lock,
        "after_deadline": after,
        "today": today.isoformat(),
    }
    if after:
        return info
    if git_dirty is not False:  # dirty, or unknown (no git checkout): a copy could reset the lock
        raise SystemExit(
            "--final-pinpoint-eval needs a git checkout with a clean tree before the deadline: "
            "uncommitted code is not a reproducible method (CR-06). Commit first."
        )
    for claimed in ([lock] if lock is not None else []) + _locks_in_git_history():
        if claimed.get("method_fingerprint") != fingerprint:
            raise SystemExit(
                f"PinPoint labels were already scored for method {claimed.get('method_fingerprint')} "
                f"({claimed.get('config_path')}, {claimed.get('claimed_on')}). Scoring another method before "
                f"{SUBMISSION_DEADLINE} would tune on PinPoint (DR-02). Tune on CIRR val instead."
            )
    return info


def _record_final_pinpoint_eval(info: dict[str, Any] | None) -> None:
    """Write the team-wide claim after a successful PinPoint scoring (first time only)."""
    if not info or info["after_deadline"] or info["locked_method"] is not None:
        return
    path = _final_eval_lock_path()
    if path.exists():  # another run claimed while this one was running: never overwrite it
        current = _read_json(path)
        if current["method_fingerprint"] != info["method_fingerprint"]:
            raise SystemExit(
                f"{path} was claimed for method {current['method_fingerprint']} while this run "
                f"({info['method_fingerprint']}) was scoring. Two methods were scored on PinPoint: "
                f"report it to the team; the existing lock is kept."
            )
        return
    lock = {
        "method_fingerprint": info["method_fingerprint"],
        "config_path": info["config_path"],
        "claimed_on": info["today"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, lock)
    print(f"[Eval] PinPoint labels claimed for method {lock['method_fingerprint']} until "
          f"{SUBMISSION_DEADLINE}: commit {path}.")


def _final_eval_claim(args: argparse.Namespace, dataset_type: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Check (or refuse) PinPoint scoring at the START of a phase, before any long run."""
    if dataset_type == "pinpoint" and args.final_pinpoint_eval:
        info = _check_final_pinpoint_eval(cfg, args.top_k, args.config, git_dirty=_git_state()["git_dirty"])
        if args.allow_fallback and not info["after_deadline"]:
            # A fallback run never records the lock, so it must not score labels either.
            raise SystemExit(
                f"--final-pinpoint-eval cannot be combined with --allow-fallback before "
                f"{SUBMISSION_DEADLINE} (DR-02)."
            )
        return info
    return None


def _eval_qrels(args: argparse.Namespace, dataset_type: str, ds: Any) -> dict[str, Any]:
    """PinPoint labels are only scored on explicit request (claimed by _final_eval_claim)."""
    if dataset_type == "pinpoint" and not args.final_pinpoint_eval:
        if ds.qrels:
            print("[Eval] PinPoint labels present but not scored (pass --final-pinpoint-eval "
                  "for post-competition analysis only).")
        return {}
    return ds.qrels


def _git_state() -> dict[str, Any]:
    """Commit and dirty flag of the repo the run came from (None outside git)."""
    import subprocess

    def _git(*cmd: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
            )
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = _git("status", "--porcelain")
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def _run_config(args: argparse.Namespace) -> dict[str, Any]:
    """Which config, data and code produced a run (REQ CR-06 traceability).

    Call it at the START of a phase, so the hash is that of the config that was
    loaded, not of a file edited while the run was going."""
    return {
        "config_path": str(args.config),
        "config_sha256": _sha256(Path(args.config)),
        "dataset_type": args.dataset_type,
        # PinPointEvalDataset ignores --split.
        "split": args.split if args.dataset_type == "cirr" else None,
        "data_dir": args.data_dir,
        "index_dir": args.index_dir,
        "top_k": int(args.top_k),
        "allow_fallback": bool(args.allow_fallback),
        **_git_state(),
    }


def _work_dir(args: argparse.Namespace) -> Path:
    return Path(args.work_dir) if args.work_dir else Path(args.output_dir) / "work"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_stage1(work: Path, cfg: dict[str, Any]) -> tuple[dict[str, Any], list[Stage1Record]]:
    meta_path = work / STAGE1_META
    if not meta_path.exists():
        raise SystemExit(f"No stage-1 output in '{work}'. Run --phase stage1 first.")
    meta = _read_json(meta_path)
    if meta["stage1_fingerprint"] != stage1_fingerprint(cfg):
        raise SystemExit(
            "The retriever / normalizer / index / stage1_pool_size config differs from the "
            "one used for --phase stage1. Re-run stage1 with this config (or use its config)."
        )
    if _sha256(work / STAGE1_FILE) != meta["stage1_run_id"]:
        raise SystemExit(f"'{STAGE1_FILE}' was modified after --phase stage1 wrote it. Re-run stage1.")
    with (work / STAGE1_FILE).open(encoding="utf-8") as fh:
        records = [Stage1Record.from_json(line) for line in fh if line.strip()]
    return meta, records


def _parse_shard(spec: str) -> tuple[int, int]:
    try:
        shard_i, shard_n = (int(v) for v in spec.split("/"))
    except ValueError:
        raise SystemExit(f"Invalid --shard '{spec}' (expected 'i/n').") from None
    if not 0 <= shard_i < shard_n:
        raise SystemExit(f"Invalid --shard '{spec}'.")
    return shard_i, shard_n


def _select_query_ids(
    records: list[Stage1Record], path: Path | None, meta: dict[str, Any]
) -> tuple[list[Stage1Record], str | None]:
    if path is None:
        return records, None
    if meta["dataset_type"] != "cirr" or (meta.get("run_config") or {}).get("split") != "val":
        raise SystemExit("--query-ids requires a cache built from CIRR val.")
    try:
        data = path.read_bytes()
        query_ids = json.loads(data)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read --query-ids {path}: {exc}") from exc
    if not isinstance(query_ids, list) or not query_ids or any(
        not isinstance(qid, str) or not qid for qid in query_ids
    ):
        raise SystemExit("--query-ids must be a nonempty JSON array of query ID strings.")
    wanted = set(query_ids)
    if len(wanted) != len(query_ids):
        raise SystemExit("--query-ids contains duplicate IDs.")
    selected = [record for record in records if record.query_id in wanted]
    missing = wanted.difference(record.query_id for record in selected)
    if missing:
        raise SystemExit(f"--query-ids contains {len(missing)} IDs absent from the stage-1 cache.")
    return selected, hashlib.sha256(data).hexdigest()


def _rerank_meta_path(work: Path, tag: str) -> Path:
    return work / f"rerank_meta.{tag}.json"


def _has_run_lines(path: Path, run_id: str) -> bool:
    with path.open(encoding="utf-8") as fh:
        return any(line.strip() and json.loads(line).get("stage1_run") == run_id for line in fh)


def _read_scores(
    paths: list[Path], run_id: str
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, set[str]]]:
    """Scores of the given stage-1 run, merged over the given (verified) shard files.

    Returns query_id -> {candidate: p_yes}, query_id -> ms per candidate, and
    query_id -> candidates whose score came from a fallback reranker. Lines from
    another stage-1 run are ignored. Values must be finite probabilities.
    """
    scores: dict[str, dict[str, float]] = {}
    fallback: dict[str, set[str]] = {}
    ms_sum: Counter[str] = Counter()
    n_sum: Counter[str] = Counter()
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("stage1_run") != run_id:
                    continue
                qid = row["query_id"]
                for cid, p in row["scores"].items():
                    if not (isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0):
                        raise SystemExit(f"Invalid P(yes) {p!r} for ({qid}, {cid}) in {path.name}.")
                scores.setdefault(qid, {}).update(row["scores"])
                if row.get("fallback", True):  # missing flag = untrusted
                    fallback.setdefault(qid, set()).update(row["scores"])
                ms_sum[qid] += float(row["rerank_ms"])
                n_sum[qid] += len(row["scores"])
    ms_per_cand = {q: ms_sum[q] / n_sum[q] for q in n_sum if n_sum[q]}
    return scores, ms_per_cand, fallback


def _load_verified_scores(
    work: Path, cfg: dict[str, Any], run_id: str
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], dict[str, float], dict[str, set[str]]]:
    """Reranker scores of this stage-1 run, read only from shard files whose meta vouches for them.

    Refuses scores made with another reranker config, files changed after
    `--phase rerank` recorded them, and score files without a meta. Returns
    (metas, scores, ms per candidate, fallback-scored candidates) as `_read_scores`.
    """
    metas: list[dict[str, Any]] = []
    verified: list[Path] = []
    for meta_path in sorted(work.glob("rerank_meta.*.json")):
        meta = _read_json(meta_path)
        if meta.get("stage1_run_id") != run_id:
            continue  # scores of an older stage-1 run: never used
        if meta["rerank_fingerprint"] != rerank_fingerprint(cfg):
            raise SystemExit(
                "Cached reranker scores were produced with a different reranker config "
                "(model / dtype / instruction / pixels). Re-run --phase rerank."
            )
        tag = meta_path.name[len("rerank_meta.") : -len(".json")]
        if _sha256(work / f"rerank_scores.{tag}.jsonl") != meta["scores_sha256"]:
            raise SystemExit(
                f"rerank_scores.{tag}.jsonl differs from what --phase rerank recorded. If a "
                f"rerank run was interrupted, re-run --phase rerank (it resumes from the "
                f"verified part); if the file was edited, delete it and its meta."
            )
        metas.append(meta)
        verified.append(work / f"rerank_scores.{tag}.jsonl")
    orphans = [
        f.name
        for f in sorted(work.glob(SCORES_GLOB))
        if f not in verified and _has_run_lines(f, run_id)
    ]
    if orphans:
        raise SystemExit(
            f"Score files without a matching rerank_meta for this stage-1 run: {orphans}. "
            f"They were not written (or not finished) by --phase rerank; re-run it or delete them."
        )
    if not metas:
        raise SystemExit(f"No reranker scores for this stage-1 run in '{work}'. Run --phase rerank.")
    scores, ms_per_cand, by_fallback = _read_scores(verified, run_id)
    return metas, scores, ms_per_cand, by_fallback


def _finalize(
    predictions: list[QueryPrediction],
    diagnostics: dict[str, Any],
    expected_ids: list[str],
    qrels: dict[str, Any],
    out_dir: Path,
    do_not_submit: str | None,
) -> Path:
    """Export, score and write diagnostics. Name invalid ZIPs at creation."""
    diag_file = out_dir / "pipeline_diagnostics.json"
    # Never leave an earlier run's zip or diagnostics beside this export (e.g. if validation fails).
    for old in (diag_file, out_dir / "codabench_submission.zip"):
        old.unlink(missing_ok=True)
    for stale in out_dir.glob("codabench_submission.*_DO_NOT_SUBMIT.zip"):
        stale.unlink()
    sub_paths = export_codabench_submission(
        predictions=predictions, output_dir=out_dir, expected_query_ids=expected_ids,
        do_not_submit=do_not_submit,
    )
    zip_path = Path(sub_paths["zip"])

    if qrels:
        metrics = evaluate_predictions(predictions, qrels)
        diagnostics["evaluation_metrics"] = metrics
        print("\n=== Retrieval Quality Metrics ===")
        print(format_metrics_markdown(metrics))
    _write_json(diag_file, diagnostics)
    if do_not_submit:
        reason = {
            "FALLBACK": "Fallback models were used.",
            "LORA": "Experimental MERIT LoRA adapter.",
            "SUBSET": "Only a subset of the queries was fused.",
        }.get(do_not_submit, do_not_submit)
        print(f"\n[WARNING] {reason} This output is NOT a valid submission.")
    print(f"\n[Done] Submission exported to: {zip_path}")
    print(f"[Done] Diagnostics saved to:   {diag_file}")
    return zip_path


def _prepare_index(pipeline: AutonomousCIRPipeline, ds: Any, index_dir: str | None) -> None:
    if index_dir and Path(index_dir, "index_metadata.json").exists():
        pipeline.load_gallery_index(index_dir, corpus=ds.corpus)
    else:
        pipeline.build_gallery_index(ds.corpus, save_dir=index_dir)


def _peak(perfs: list[dict[str, Any]], key: str) -> float:
    return max((float(p["memory_footprint"][key]) for p in perfs), default=0.0)


# ---- phases ---------------------------------------------------------------------
def phase_all(args: argparse.Namespace) -> Path:
    run_cfg = _run_config(args)
    final_eval = _final_eval_claim(args, args.dataset_type, _load_cfg(args.config))
    ds = _load_dataset(args)
    expected_ids = _submission_query_ids(args.submission_queries, [q.query_id for q in ds.queries])
    # Strict by default: fail instead of silently using stand-in models (REQ CR-06).
    pipeline = AutonomousCIRPipeline(args.config, allow_local_fallback=args.allow_fallback,
                                    lora_adapter=args.lora_adapter)
    print("\n=== Parameter & License Compliance Audit (<= 4B Cap) ===")
    print(pipeline.auditor.to_markdown_table())
    _prepare_index(pipeline, ds, args.index_dir)

    predictions, diagnostics = pipeline.retrieve_batch(ds.queries, top_k=args.top_k)
    diagnostics["execution_mode"] = "one_pass"
    diagnostics["run_config"] = run_cfg
    diagnostics["pinpoint_labels_scored"] = bool(args.dataset_type == "pinpoint" and args.final_pinpoint_eval)
    diagnostics["final_pinpoint_eval"] = final_eval
    do_not_submit = "FALLBACK" if pipeline.fallback_components else None
    if args.lora_adapter is not None:
        do_not_submit = "LORA"
    if (
        pipeline.shared_qwen and do_not_submit is None
        and (run_cfg["git_dirty"] is not False or not run_cfg["git_commit"])
    ):
        do_not_submit = "UNCOMMITTED"
    diagnostics["model_mode"]["valid_for_submission"] = do_not_submit is None
    zip_path = _finalize(
        predictions,
        diagnostics,
        expected_ids,
        _eval_qrels(args, args.dataset_type, ds),
        Path(args.output_dir),
        do_not_submit,
    )
    if do_not_submit is None:
        _record_final_pinpoint_eval(final_eval)
    return zip_path


def phase_stage1(args: argparse.Namespace) -> Path:
    run_cfg = _run_config(args)
    cfg = _load_cfg(args.config)
    ds = _load_dataset(args)
    pipeline = AutonomousCIRPipeline(
        cfg, allow_local_fallback=args.allow_fallback, load_reranker=False
    )
    _prepare_index(pipeline, ds, args.index_dir)

    work = _work_dir(args)
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / (STAGE1_FILE + ".tmp")
    pipeline.profiler.start_session()
    with tmp.open("w", encoding="utf-8") as fh:
        for q in ds.queries:
            rec = pipeline.run_stage1(q, top_k=args.top_k)
            pipeline.profiler.record_query(rec.stage1_ms)
            fh.write(rec.to_json() + "\n")
    perf = pipeline.profiler.end_session()
    tmp.replace(work / STAGE1_FILE)

    _write_json(
        work / STAGE1_META,
        {
            # Rerank scores are bound to this exact file (see _read_scores).
            "stage1_run_id": _sha256(work / STAGE1_FILE),
            "stage1_fingerprint": stage1_fingerprint(cfg),
            "run_config": run_cfg,
            "dataset_type": args.dataset_type,
            "num_queries": len(ds.queries),
            "top_k": int(args.top_k),
            "fallback_components": list(pipeline.fallback_components),
            "dag_head_enabled": bool(pipeline.dag_combiner.enabled),
            "dag_head_trained": bool(pipeline.dag_combiner.has_trained_weights),
            "audit_components": pipeline.auditor.to_dict()["components"],
            "offline_indexing_cost": pipeline.index.indexing_stats,
            "runtime_performance": perf,
        },
    )
    print(f"[Stage1] {len(ds.queries)} queries -> {work / STAGE1_FILE}")
    return work


def phase_rerank(args: argparse.Namespace) -> Path:
    cfg = _load_cfg(args.config)
    work = _work_dir(args)
    meta1, records = _read_stage1(work, cfg)
    records, selection_sha = _select_query_ids(records, args.query_ids, meta1)
    run_id = meta1["stage1_run_id"]
    if not cfg.get("reranker", {}).get("enabled", True):
        print("[Rerank] reranker.enabled is false: nothing to score.")
        return work
    if args.score_full_pool and meta1["dataset_type"] == "pinpoint":
        raise SystemExit("--score-full-pool exists for tuning and is refused on PinPoint (DR-02).")

    shard_i, shard_n = _parse_shard(args.shard)
    tag = f"shard{shard_i}-of-{shard_n}"
    if selection_sha:
        tag += f"-ids-{selection_sha[:16]}"
    fingerprint = rerank_fingerprint(cfg)
    for meta_path in work.glob("rerank_meta.*.json"):
        other = _read_json(meta_path)
        if other.get("stage1_run_id") == run_id and other["rerank_fingerprint"] != fingerprint:
            raise SystemExit(
                f"'{meta_path.name}' scored this stage-1 run with a different reranker config. "
                f"Use another --work-dir or delete the rerank_* files."
            )

    scores_path = work / f"rerank_scores.{tag}.jsonl"
    meta_path = _rerank_meta_path(work, tag)
    old = _read_json(meta_path) if meta_path.exists() else {}
    same_run = old.get("stage1_run_id") == run_id
    # Trust only the prefix of our own file that a previous session vouched for.
    # Anything else is never re-hashed into validity (it would launder edits).
    if scores_path.exists():
        data = scores_path.read_bytes()
        if same_run:
            n = int(old.get("scores_bytes", -1))
            if n < 0 or len(data) < n or hashlib.sha256(data[:n]).hexdigest() != old["scores_sha256"]:
                raise SystemExit(
                    f"'{scores_path.name}' was modified after --phase rerank recorded it. "
                    f"Delete rerank_scores.{tag}.jsonl and rerank_meta.{tag}.json, then re-run."
                )
            if len(data) > n:
                print(f"[Rerank] Dropping {len(data) - n} unverified bytes (interrupted session); rescoring them.")
                with scores_path.open("r+b") as fh:
                    fh.truncate(n)
        elif _has_run_lines(scores_path, run_id):
            raise SystemExit(
                f"'{scores_path.name}' holds scores for this stage-1 run that no --phase rerank "
                f"session recorded. Delete it before re-running."
            )

    readable = [scores_path] if scores_path.exists() else []
    for other_meta in sorted(work.glob("rerank_meta.*.json")):
        other_tag = other_meta.name[len("rerank_meta.") : -len(".json")]
        other = _read_json(other_meta)
        other_file = work / f"rerank_scores.{other_tag}.jsonl"
        if (
            other_tag != tag
            and other.get("stage1_run_id") == run_id
            and other_file.exists()
            and _sha256(other_file) == other.get("scores_sha256")
        ):
            readable.append(other_file)
    done, _, done_by_fallback = _read_scores(readable, run_id)
    if done_by_fallback and not args.allow_fallback:
        raise FallbackModelError(
            f"'{work}' holds reranker scores produced by a fallback model. Delete the "
            f"rerank_* files before a strict run, so they cannot reach a submission."
        )
    reranker = build_reranker(cfg, allow_fallback=args.allow_fallback)
    fallbacks = reranker_fallbacks(reranker)
    if fallbacks and not args.allow_fallback:
        raise FallbackModelError("Strict mode: " + "; ".join(fallbacks))
    auditor = PipelineComplianceAuditor(max_budget=_budget(cfg))
    register_reranker(auditor, reranker, cfg)

    sessions = old.get("sessions", []) if same_run else []
    fallback_components = sorted(set(old.get("fallback_components", [])) | set(fallbacks)) if same_run else fallbacks
    hasher = hashlib.sha256(scores_path.read_bytes() if scores_path.exists() else b"")
    size = scores_path.stat().st_size if scores_path.exists() else 0

    def write_meta(extra_sessions: list[dict[str, Any]]) -> None:
        # Running hash: checkpoints stay cheap, so a crash loses at most a few queries.
        _write_json(
            meta_path,
            {
                "stage1_run_id": run_id,
                "rerank_fingerprint": fingerprint,
                "fallback_components": fallback_components,
                "audit_components": auditor.to_dict()["components"],
                # Sessions that scored something; peak memory is the max over them.
                "sessions": sessions + extra_sessions,
                "scores_bytes": size,
                "scores_sha256": hasher.hexdigest(),
            },
        )

    gate, gate_enabled = build_gate(cfg)
    profiler = SystemProfiler()
    profiler.start_session()
    scored_pairs = 0
    last_checkpoint = time.perf_counter()
    with scores_path.open("ab") as fh:
        for i, rec in enumerate(records):
            if i % shard_n != shard_i or not rec.candidate_ids:
                continue
            if args.score_full_pool:
                k = len(rec.candidate_ids)
            else:
                k, _ = gate_decision(rec, gate, gate_enabled)
            have = done.get(rec.query_id, {})
            need = [c for c in rec.candidate_ids[:k] if c not in have]
            if not need:
                continue
            t0 = time.perf_counter()
            probs = score_record(reranker, rec, need)
            ms = (time.perf_counter() - t0) * 1000.0
            line = (
                json.dumps(
                    {
                        "query_id": rec.query_id,
                        "scores": probs,
                        "rerank_ms": round(ms, 3),
                        "stage1_run": run_id,
                        "fallback": bool(fallbacks),
                    }
                )
                + "\n"
            ).encode("utf-8")
            fh.write(line)
            fh.flush()  # every finished query survives an interruption
            hasher.update(line)
            size += len(line)
            profiler.record_query(ms, len(need))
            scored_pairs += len(need)
            if time.perf_counter() - last_checkpoint > 30.0:
                write_meta([])
                last_checkpoint = time.perf_counter()
    session = profiler.end_session()
    write_meta([session] if scored_pairs else [])
    print(f"[Rerank] {tag}: scored {scored_pairs} new (query, candidate) pairs in {work}")
    return work


def phase_fuse(args: argparse.Namespace) -> Path:
    run_cfg = _run_config(args)
    cfg = _load_cfg(args.config)
    work = _work_dir(args)
    meta1, records = _read_stage1(work, cfg)
    run_id = meta1["stage1_run_id"]
    if args.dataset_type != meta1["dataset_type"]:
        # Otherwise PinPoint labels could be scored (and tuned on) through a cirr-typed cache.
        raise SystemExit(
            f"--dataset-type {args.dataset_type} differs from the stage-1 run "
            f"({meta1['dataset_type']}); use the same type or re-run stage1."
        )
    final_eval = _final_eval_claim(args, meta1["dataset_type"], cfg)
    ds = _load_dataset(args)
    if [q.query_id for q in ds.queries] != [r.query_id for r in records]:
        raise SystemExit("stage1.jsonl does not match the dataset's queries; re-run --phase stage1.")
    records, selection_sha = _select_query_ids(records, args.query_ids, meta1)
    shard_i, shard_n = _parse_shard(args.shard)
    subset = shard_n > 1 or selection_sha is not None
    if subset:
        if meta1["dataset_type"] == "pinpoint":
            raise SystemExit(
                "--shard with --phase fuse evaluates a CIRR subset; a PinPoint run must fuse every query."
            )
        # Same selection as `--phase rerank --shard i/n`.
        records = [r for i, r in enumerate(records) if i % shard_n == shard_i]
        if not records:
            raise SystemExit("The selected query subset is empty.")
    expected_ids = _submission_query_ids(args.submission_queries, [r.query_id for r in records])
    # One-pass searches max(top_k, stage1_pool_size) candidates: same pool or refuse.
    pool = int(cfg.get("reranker", {}).get("adaptive_gate", {}).get("stage1_pool_size", 50))
    if max(int(args.top_k), pool) != max(int(meta1["top_k"]), pool):
        raise SystemExit(
            f"--top-k {args.top_k} changes the stage-1 pool size used by --phase stage1 "
            f"(top_k {meta1['top_k']}); re-run stage1 with this --top-k."
        )

    rerank_on = bool(cfg.get("reranker", {}).get("enabled", True))
    fallbacks = list(meta1["fallback_components"])
    audit = PipelineComplianceAuditor(max_budget=_budget(cfg))
    for comp in meta1["audit_components"]:
        audit.add_audited_component(comp)

    scores: dict[str, dict[str, float]] = {}
    ms_per_cand: dict[str, float] = {}
    by_fallback: dict[str, set[str]] = {}
    metas: list[dict[str, Any]] = []
    if rerank_on:
        metas, scores, ms_per_cand, by_fallback = _load_verified_scores(work, cfg, run_id)
        for comp in metas[0]["audit_components"]:
            audit.add_audited_component(comp)

    gate, gate_enabled = build_gate(cfg)
    fusion_cfg = cfg.get("fusion", {})
    k_final = max(1, min(50, int(args.top_k)))
    predictions: list[QueryPrediction] = []
    missing: list[str] = []
    used_fallback_scores = False
    for rec in records:
        probs: dict[str, float] = {}
        k, reason = 0, None
        if rerank_on and rec.candidate_ids:
            k, reason = gate_decision(rec, gate, gate_enabled)
            have = scores.get(rec.query_id, {})
            need = rec.candidate_ids[:k]
            if any(c not in have for c in need):
                missing.append(rec.query_id)
                continue
            probs = {c: have[c] for c in need}  # only what the gate selects
            used_fallback_scores |= bool(by_fallback.get(rec.query_id, set()) & set(need))
        t0 = time.perf_counter()
        top = fuse_record(rec, probs, fusion_cfg, k_final)
        fuse_ms = (time.perf_counter() - t0) * 1000.0
        latency = rec.stage1_ms + k * ms_per_cand.get(rec.query_id, 0.0) + fuse_ms
        predictions.append(
            QueryPrediction(
                query_id=rec.query_id,
                ranked_image_ids=[c.image_id for c in top],
                candidates=top,
                reranked_count=k,
                latency_ms=round(latency, 3),
                gate_reason=reason,
            )
        )
    if missing:
        raise SystemExit(
            f"{len(missing)} queries lack reranker scores for the gate-selected candidates "
            f"(e.g. {missing[:3]}). Run --phase rerank with this config (or --score-full-pool)."
        )
    if used_fallback_scores:
        note = "reranker: cached scores produced by a fallback reranker (lightweight_local_reranker)"
        if note not in fallbacks:
            fallbacks.append(note)
    if fallbacks and not args.allow_fallback:
        raise FallbackModelError(
            "Strict mode: these cached outputs come from fallback models:"
            + "".join(f"\n  - {f}" for f in fallbacks)
        )

    stage_perf: dict[str, Any] = {"stage1": meta1["runtime_performance"]}
    rerank_sessions = [s for m in metas for s in m.get("sessions", [])]
    if rerank_on:
        stage_perf["rerank_sessions"] = rerank_sessions
    measured = [meta1["runtime_performance"], *rerank_sessions]

    profiler = SystemProfiler()
    profiler.latencies_ms = [p.latency_ms for p in predictions]
    profiler.reranked_counts = [p.reranked_count for p in predictions]
    profiler._total_wall_sec = sum(profiler.latencies_ms) / 1000.0
    perf = profiler.summary()
    # Hardware/memory come from the processes that ran the models, not from fuse.
    perf["hardware"] = meta1["runtime_performance"]["hardware"]
    perf["memory_footprint"] = {
        "peak_cpu_rss_mb": _peak(measured, "peak_cpu_rss_mb"),
        "peak_gpu_vram_mb": _peak(measured, "peak_gpu_vram_mb"),
    }
    perf["per_phase"] = stage_perf
    perf["latency_note"] = (
        "two-phase: per-query latency = stage-1 time + gate-selected candidates x measured "
        "reranker ms/candidate for that query + fusion time (model loading excluded, as in "
        "one-pass). Peak memory = max over phase processes; shards run concurrently on one "
        "GPU add up. Hardware per phase is listed under per_phase."
    )

    diagnostics = {
        "execution_mode": "two_phase",
        # Config of the fuse step; the stage-1 run's own config is kept beside it
        # (fingerprints already guarantee the stage-1/rerank outputs match it).
        "run_config": run_cfg,
        "stage1_run_config": meta1.get("run_config"),
        "model_mode": {
            "fallback_mode": bool(fallbacks),
            "fallback_components": fallbacks,
            # A subset export misses queries: never a submission either.
            "valid_for_submission": not fallbacks and not subset,
            "dag_head_enabled": meta1["dag_head_enabled"],
            "dag_head_trained": meta1["dag_head_trained"],
        },
        "query_subset": (
            {
                "shard": f"{shard_i}/{shard_n}",
                "num_queries": len(records),
                "of_queries": meta1["num_queries"],
                **({"query_ids_sha256": selection_sha} if selection_sha else {}),
            }
            if subset
            else None
        ),
        "compliance_audit": audit.to_dict(),
        "offline_indexing_cost": meta1["offline_indexing_cost"],
        "runtime_performance": perf,
        "rerank_gate_reasons": dict(Counter(p.gate_reason for p in predictions if p.gate_reason)),
        "cache_integrity": {
            "stage1_sha256": run_id,
            "stage1_meta_sha256": _sha256(work / STAGE1_META),
            "rerank_scores_sha256": sorted(m["scores_sha256"] for m in metas),
        },
        "pinpoint_labels_scored": bool(meta1["dataset_type"] == "pinpoint" and args.final_pinpoint_eval),
        "final_pinpoint_eval": final_eval,
    }
    qrels = _eval_qrels(args, meta1["dataset_type"], ds)
    if subset:
        qrels = {qid: qrels[qid] for qid in expected_ids if qid in qrels}
    zip_path = _finalize(
        predictions,
        diagnostics,
        expected_ids,
        qrels,
        Path(args.output_dir),
        "FALLBACK" if fallbacks else ("SUBSET" if subset else None),
    )
    if not fallbacks:  # a debug run never claims the team's method
        _record_final_pinpoint_eval(final_eval)
    return zip_path


def main(argv: list[str] | None = None) -> Path:
    # Audit tables print "≤"; never crash on a cp1252 console or a redirected stdout.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = _parse_args(argv)
    if args.phase != "all" and shared_qwen_enabled(_load_cfg(args.config)):
        raise SystemExit("Shared Qwen requires --phase all so both stages use the same live weights.")
    handler = {
        "all": phase_all,
        "stage1": phase_stage1,
        "rerank": phase_rerank,
        "fuse": phase_fuse,
    }[args.phase]
    return handler(args)


if __name__ == "__main__":
    main()
