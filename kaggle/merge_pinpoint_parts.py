"""Join the outputs of `build_pinpoint_shared_qwen.py --part i/n` into one complete run folder.

    python kaggle/merge_pinpoint_parts.py --data-dir data/pinpoint --output outputs/kaggle_runs/pinpoint_v10_d100 PART1 PART2

Every part encoded the gallery itself, with the same code, weights and settings. The merged folder has the files that
scripts/score_pinpoint.py expects. Labels are not read here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from pinpoint_shared_qwen import (
    INDEX_KEYS, RUN_FILE, finalize_rankings, pool_depth, sha256_file, write_json, write_line,
)
from src.data.pinpoint_dataset import OFFICIAL_INDEX, OFFICIAL_PARQUET, PinPointEvalDataset

SAME_KEYS = (*INDEX_KEYS, "config_path", "config_sha256", "compliance_audit", "gallery_manifest", "gallery_images",
             "gallery_missing", "parquet_sha256", "index_signatures_sha256", "gpu", "torch", "transformers")
PART_KEYS = ("part", "queries", "git_commit", "kaggle_resume_from", "gpu", "torch", "transformers", "model_load_seconds",
             "gallery_index", "query_encoding", "stage1", "stage2", "wall_seconds")


def read_lines(path: Path) -> list[str]:
    """Split on newlines only: str.splitlines also cuts at U+2028, which the JSON keeps unescaped."""
    with path.open(encoding="utf-8", newline="\n") as stream:
        return [line.rstrip("\n") for line in stream if line.strip()]


def check_row(row: dict[str, Any], candidate_ids: list[str], depth: int) -> None:
    """The row must score exactly the Stage 1 pool and list its fused candidates from best to worst."""
    scores = [candidate["final_score"] for candidate in row["candidates"]]
    if (len(candidate_ids) != depth or row["p_yes"].keys() != set(candidate_ids)
            or [candidate["image_id"] for candidate in row["candidates"]] != row["image_ids"]
            or scores != sorted(scores, reverse=True)):
        raise ValueError(f"Stage 2 row {row['query_id']} does not match its Stage 1 pool or its scores")


def read_part(folder: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """run.json, the Stage 1 lines and the Stage 2 rows of one finished part."""
    run = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    stage1_sha = run["stage1"]["stage1_sha256"]
    if run.get("fallback_mode") is not False or run.get("part_complete") is not True:
        raise ValueError(f"{folder} is not a finished part made with the real models")
    if sha256_file(folder / "stage1.jsonl") != stage1_sha or sha256_file(folder / "stage2.jsonl") != run["stage2"]["stage2_sha256"]:
        raise ValueError(f"{folder} changed after the run")
    records = [(json.loads(line), line) for line in read_lines(folder / "stage1.jsonl")]
    stage1 = {record["query_id"]: line for record, line in records}
    rows = {row["query_id"]: row for row in map(json.loads, read_lines(folder / "stage2.jsonl"))}
    if stage1.keys() != rows.keys() or any(row["stage1_sha256"] != stage1_sha for row in rows.values()):
        raise ValueError(f"{folder} has Stage 2 rows from another Stage 1 file")
    for record, _ in records:
        check_row(rows[record["query_id"]], record["candidate_ids"], pool_depth(run["config"]))
    return run, stage1, rows


def merge(folders: list[Path], output: Path, query_ids: list[str], gallery_ids: set[str]) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    parts = sorted((read_part(folder) for folder in folders), key=lambda part: part[0]["part"])
    runs = [run for run, _, _ in parts]
    if [run["part"] for run in runs] != [[i, len(runs)] for i in range(1, len(runs) + 1)]:
        raise ValueError(f"Expected parts 1 to {len(runs)}, found {[run['part'] for run in runs]}")
    different = [key for key in SAME_KEYS if any(run[key] != runs[0][key] for run in runs)]
    if different:
        raise ValueError(f"The parts differ in {different}")
    wanted = sorted(query_ids)
    if sorted(q for _, _, rows in parts for q in rows) != wanted:
        raise ValueError("The parts do not cover every query exactly once")
    lines = {q: line for _, stage1, _ in parts for q, line in stage1.items()}
    rows = {q: row for _, _, part_rows in parts for q, row in part_rows.items()}

    output.mkdir(parents=True)
    (output / "stage1.jsonl").write_text("".join(lines[q] + "\n" for q in wanted), encoding="utf-8", newline="\n")
    stage1_sha = sha256_file(output / "stage1.jsonl")
    ordered = [{**rows[q], "stage1_sha256": stage1_sha} for q in wanted]
    with (output / "stage2.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in ordered:
            write_line(stream, row)
    run = {
        **runs[0], "part": None, "complete": True, "queries": len(wanted),
        "multi_image_queries": sum(r["multi_image_queries"] for r in runs),
        "stage1": {"stage1_sha256": stage1_sha},
        "stage2": {"queries_written": len(wanted), "stage2_sha256": sha256_file(output / "stage2.jsonl")},
        "merged_from": [{key: r.get(key) for key in PART_KEYS} for r in runs],
    }
    for key in ("part_complete", "query_encoding", "gallery_index", "model_load_seconds", "wall_seconds"):
        run.pop(key, None)  # They describe one part, see merged_from.
    finalize_rankings(output, run, ordered, wanted, gallery_ids)
    write_json(output / RUN_FILE, run)
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", type=Path, nargs="+", help="Folders with run.json, stage1.jsonl and stage2.jsonl.")
    parser.add_argument("--data-dir", type=Path, required=True, help="PinPoint root with the parquet and index file.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    ds = PinPointEvalDataset(args.data_dir, for_training=False)
    first = json.loads((args.parts[0] / RUN_FILE).read_text(encoding="utf-8"))
    for name, key in ((OFFICIAL_PARQUET, "parquet_sha256"), (OFFICIAL_INDEX, "index_signatures_sha256")):
        if sha256_file(args.data_dir / name) != first[key]:
            raise SystemExit(f"Local {name} differs from the one used on Kaggle")
    gallery = {item.image_id for item in ds.corpus} - set(first["gallery_missing"])
    run = merge(args.parts, args.output, [q.query_id for q in ds.queries], gallery)
    print(f"{run['queries']:,} queries in {args.output}, valid_for_submission={run['valid_for_submission']}")


if __name__ == "__main__":
    main()
