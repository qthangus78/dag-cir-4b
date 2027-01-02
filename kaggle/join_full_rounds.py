"""Join every 50 + 20 ranking into one list of 7,635 PinPoint queries and write the ZIP files. No label is read here."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import CLUSTER_OUT, DATA, FULL_OUT, ROUND_BASELINE, SHARED_OUT
from cluster_rounds import LIMIT, RESULT, SCORES, digest, select
from round_scores import SEARCH, shared_queries
from full_rounds import MISSING_SHA, PARTS, PLAN, missing, result_name, scores_name, split, voted
from lora_data import Row, read, save, sha
from src.data.schemas import QueryPrediction
from src.submission.codabench_exporter import export_codabench_submission, phase_predictions
from wemm_lora_eval import release_queries


def joined(rows: list[Row], sources: list[dict[str, list[str]]]) -> dict[str, list[str]]:
    """Later sources win. Every query needs 50 different photos and none of its own reference photos."""
    found = {q: images for source in sources for q, images in source.items()}
    if set(found) != {r["query_id"] for r in rows}:
        raise ValueError(f"{len(found)} rankings for {len(rows)} queries")
    for r in rows:
        images = found[r["query_id"]]
        if len(images) != 50 or len(set(images)) != 50 or set(images) & set(r["reference_ids"]):
            raise ValueError(f"Invalid top 50: {r['query_id']}")
    return {r["query_id"]: found[r["query_id"]] for r in rows}


def part_rankings(rows: list[Row], sample: list[str], folder: Path) -> list[dict[str, list[str]]]:
    left = missing(rows, sample)
    if digest(left) != MISSING_SHA:
        raise ValueError("Other queries")
    refs = {r["query_id"]: r["reference_ids"] for r in rows}
    found = []
    for source, ids in ((CLUSTER_OUT, select(rows)), (SHARED_OUT, shared_queries(rows, LIMIT))):
        run = read(source / RESULT)
        if (run["plan"] != SEARCH or not run["complete"] or run["labels_read"] or run["fallback_mode"]
                or run["valid_for_submission"] or run["parameters"] > 4_000_000_000
                or sha(source / SCORES) != run["scores_sha256"] or set(run["rankings"]) != set(ids)
                or run["queries"] != {q: refs[q] for q in ids}):
            raise ValueError(f"Invalid 50 + 20 cache in {source}")
        found.append(run["rankings"])
    for part in range(1, PARTS + 1):
        run = read(folder / result_name(part))
        if (run["plan"] != PLAN or run["part"] != part or not run["complete"] or run["labels_read"] or run["fallback_mode"] or run["valid_for_submission"]
                or run["parameters"] > 4_000_000_000 or run["scores_sha256"] != sha(folder / scores_name(part))
                or run["queries"] != split(rows, left, part) or set(run["rankings"]) != set(run["queries"])):
            raise ValueError(f"Unexpected or incomplete part {part}")
        found.append(run["rankings"])
    return found


def main(folder: Path = FULL_OUT) -> None:
    rows = release_queries(DATA / "pinpoint_licensed.parquet")
    old = {r["query_id"]: r["ranking"] for r in map(json.loads, ROUND_BASELINE.read_text().splitlines())}
    base = joined(rows, [old, *part_rankings(rows, list(old), folder)])
    votes = voted(base, rows)
    for name, ranks in (("plain", base), ("vote_NEEDS_TA", votes)):
        (folder / name).mkdir(parents=True, exist_ok=True)
        save(folder / name / "rankings.json", ranks)
        predictions = phase_predictions([QueryPrediction(q, images) for q, images in ranks.items()], "pinpoint")
        print(name, export_codabench_submission(predictions, folder / name, do_not_submit="PENDING_REVIEW")["zip"])


if __name__ == "__main__":
    main()
