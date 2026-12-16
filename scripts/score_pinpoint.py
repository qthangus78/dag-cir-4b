"""Score a finished Kaggle PinPoint run against the PinPoint labels, under the team lock.

PinPoint is the private test (DR-02). Before the submission deadline this script
scores ONE method for the whole team, through the same lock as
`scripts/run_retrieval.py --final-pinpoint-eval` (docs/submissions/final_pinpoint_eval_lock.json):

- it refuses a dirty git tree, a run whose ranking code or config differs from
  this checkout, an incomplete run and a fallback run;
- it refuses a method other than the one already claimed;
- before the deadline it scores only the fused ranking. The Stage 1, verifier-only
  and aggregation-replay ablations are scored only after the deadline (EV-03).

Never use these numbers to choose a model, prompt, threshold or weight.

    python scripts/score_pinpoint.py --run-dir outputs/kaggle_runs/pinpoint/pinpoint_shared_qwen --data-dir data/pinpoint
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import yaml

from pinpoint_shared_qwen import (
    RUN_FILE, TOP_K, code_hashes, official_results, predictions_from_rows, strip_runtime_keys,
)
from scripts.run_retrieval import _check_final_pinpoint_eval, _git_state, _record_final_pinpoint_eval
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.evaluation.metrics import evaluate_predictions, format_metrics_markdown
from src.submission.codabench_exporter import validate_predictions


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embedded_source_sha(config_path: str = "configs/shared_qwen_huy_phuc.yaml") -> str:
    """sha256 of the code bundle the RTX notebook embeds, rebuilt from this checkout."""
    from build_pinpoint_shared_qwen import run_bundle_paths
    from build_shared_qwen_notebook import source_bundle

    return source_bundle(run_bundle_paths(config_path))[1]


def check_run(run_dir: Path, data_dir: Path, config: dict[str, Any],
              source_sha: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The run's manifest and Stage 2 rows, after every integrity check (SystemExit otherwise)."""
    run_path = run_dir / RUN_FILE
    if not run_path.is_file():
        raise SystemExit(f"No {RUN_FILE} in {run_dir}.")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    problems = []
    if not run.get("complete"):
        problems.append("the run is incomplete (smoke test or stopped early)")
    if run.get("fallback_mode") or run.get("labels_scored"):
        problems.append("the run used a fallback model or already scored labels")
    if run.get("git_dirty") is not False or not run.get("git_commit"):
        problems.append("the notebook was generated from an uncommitted checkout (CR-06)")
    if source_sha is not None and run.get("source_sha256") != source_sha:
        problems.append("the code embedded in the notebook differs from this checkout")
    if run.get("config_without_runtime_keys") != strip_runtime_keys(config):
        problems.append("its config differs from the local YAML beyond throughput settings")
    local_code = code_hashes(ROOT)
    if run.get("code_sha256") != local_code:
        changed = sorted(set(local_code.items()) ^ set((run.get("code_sha256") or {}).items()))
        problems.append(f"its ranking code differs from this checkout ({sorted({p for p, _ in changed})[:5]})")
    for name, key in (("pinpoint_licensed.parquet", "parquet_sha256"), ("index_signatures.txt", "index_signatures_sha256")):
        if _sha256(data_dir / name) != run.get(key):
            problems.append(f"local {name} differs from the one used on Kaggle")
    stage2 = run_dir / "stage2.jsonl"
    if not stage2.is_file() or _sha256(stage2) != (run.get("stage2") or {}).get("stage2_sha256"):
        problems.append("stage2.jsonl is missing or changed after the run")
    if problems:
        raise SystemExit("Cannot score this run:\n  - " + "\n  - ".join(problems))
    with stage2.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if any(row.get("fallback", True) for row in rows):
        raise SystemExit("stage2.jsonl contains rows without a real verifier score.")
    return run, rows


def replay_variants(run_dir: Path, rows: list[dict[str, Any]], config: dict[str, Any],
                    qrels: dict[str, Any]) -> dict[str, Any]:
    """After the deadline: holistic vs every per-condition aggregation, replayed from raw scores."""
    from src.evaluation.condition_replay import default_variants, replay
    from src.pipeline.stages import Stage1Record

    details = {row["query_id"]: row["verifier_detail"] for row in rows if row.get("verifier_detail")}
    stage1 = run_dir / "stage1.jsonl"
    if len(details) != len(rows) or not stage1.is_file():
        print("\nNo raw verifier scores in this run: aggregation ablations skipped.")
        return {}
    with stage1.open(encoding="utf-8") as fh:
        records = {r.query_id: r for r in (Stage1Record.from_json(line) for line in fh if line.strip())}
    rankings = replay(records, details, config["fusion"], TOP_K, default_variants())
    out = {}
    for name, predictions in rankings.items():
        out[f"replay:{name}"] = evaluate_predictions(predictions, qrels)
        print(f"\n=== PinPoint · replay {name} ===")
        print(format_metrics_markdown(out[f"replay:{name}"]))
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder with run.json and stage2.jsonl.")
    parser.add_argument("--data-dir", type=Path, required=True, help="PinPoint root with the parquet and index file.")
    parser.add_argument("--config", default="configs/shared_qwen_huy_phuc.yaml")
    parser.add_argument("--output", type=Path, help="Metrics JSON (default: <run-dir>/pinpoint_metrics.json).")
    args = parser.parse_args(argv)

    config_file = Path(args.config).resolve()
    try:
        config_rel = config_file.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"--config must be a YAML inside the repo, got {config_file}") from None
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    run, rows = check_run(args.run_dir, args.data_dir, config, embedded_source_sha(config_rel))
    if run.get("config_path", config_rel) != config_rel:
        raise SystemExit(f"The run used {run['config_path']}, not {config_rel}.")
    # Claim check BEFORE any label is read: refuses a second method before the deadline.
    claim = _check_final_pinpoint_eval(config, TOP_K, config_rel, git_dirty=_git_state()["git_dirty"])

    ds = PinPointEvalDataset(args.data_dir, for_training=False)
    query_ids = [q.query_id for q in ds.queries]
    variants = {"fused": "image_ids"}
    if claim["after_deadline"]:
        variants.update(stage1="stage1_ids", verifier="verifier_ids")
    report: dict[str, Any] = {
        "method_fingerprint": claim["method_fingerprint"], "after_deadline": claim["after_deadline"],
        "run_git_commit": run.get("git_commit"), "run_source_sha256": run.get("source_sha256"),
        "gallery_missing": len(run.get("gallery_missing", [])), "metrics": {},
    }
    for name, key in variants.items():
        predictions = predictions_from_rows(rows, key)
        validate_predictions(predictions, query_ids, min_k=1)
        report["metrics"][name] = evaluate_predictions(predictions, ds.qrels)
        if name != "fused":  # ablation files for PinPoint's evaluate.py, only after the deadline
            results = args.run_dir / f"pinpoint_results_{name}.json"
            results.write_text(json.dumps(official_results(rows, key)), encoding="utf-8")
        print(f"\n=== PinPoint · {name} ===")
        print(format_metrics_markdown(report["metrics"][name]))
    if claim["after_deadline"]:
        report["metrics"].update(replay_variants(args.run_dir, rows, config, ds.qrels))
    else:
        print("\nStage 1, verifier-only and aggregation ablations are scored only after the deadline (DR-02).")
    output = args.output or args.run_dir / "pinpoint_metrics.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _record_final_pinpoint_eval(claim)
    print(f"\nMetrics: {output}")
    return report


if __name__ == "__main__":
    main()
