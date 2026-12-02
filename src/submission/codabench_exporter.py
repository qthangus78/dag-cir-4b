"""Codabench Submission Exporter & Strict Validator (CS419 Slide 5 & Slide 7).

Validates every required submission invariant before writing files:
1. Every expected `query_id` is present.
2. Each query maps to a list of K candidate image IDs with `1 <= K <= 50`.
3. Candidate IDs per query contain zero duplicates and preserve descending priority.
4. Supports both JSON dict (`{query_id: [id1, id2, ...]}` — standard CIRR/Codabench)
   and JSONL (`{"query_id": ..., "candidate_ids": [...]}`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import zipfile

from src.data.schemas import QueryPrediction


class SubmissionFormatError(ValueError):
    """Raised when predictions violate CS419 / Codabench submission conventions."""


def validate_predictions(
    predictions: list[QueryPrediction],
    expected_query_ids: list[str] | None = None,
    min_k: int = 1,
    max_k: int = 50,
) -> None:
    if not predictions:
        raise SubmissionFormatError("Predictions list is empty.")

    seen_qids: set[str] = set()
    for pred in predictions:
        if not pred.query_id:
            raise SubmissionFormatError("Found empty query_id in predictions.")
        if pred.query_id in seen_qids:
            raise SubmissionFormatError(f"Duplicate query_id '{pred.query_id}'.")
        seen_qids.add(pred.query_id)

        k = len(pred.ranked_image_ids)
        if not (min_k <= k <= max_k):
            raise SubmissionFormatError(
                f"Query '{pred.query_id}' has {k} candidate IDs; "
                f"CS419 requires {min_k} <= K <= {max_k}."
            )
        if len(set(pred.ranked_image_ids)) != k:
            raise SubmissionFormatError(
                f"Query '{pred.query_id}' contains duplicate candidate image IDs!"
            )
        # FR-03: when scores are attached, the list must be in descending order.
        if pred.candidates:
            if [c.image_id for c in pred.candidates] != pred.ranked_image_ids:
                raise SubmissionFormatError(
                    f"Query '{pred.query_id}': ranked_image_ids and scored candidates disagree."
                )
            scores = [c.final_score for c in pred.candidates]
            if not all(math.isfinite(s) for s in scores):
                raise SubmissionFormatError(f"Query '{pred.query_id}' has a non-finite score.")
            if any(a < b for a, b in zip(scores, scores[1:])):
                raise SubmissionFormatError(
                    f"Query '{pred.query_id}' is not sorted by descending relevance."
                )

    if expected_query_ids is not None:
        expected_set = set(expected_query_ids)
        missing = expected_set - seen_qids
        extra = seen_qids - expected_set
        if missing or extra:
            raise SubmissionFormatError(
                f"Query ID mismatch! Missing={len(missing)}, Extra={len(extra)}."
            )


def export_codabench_submission(
    predictions: list[QueryPrediction],
    output_dir: str | Path,
    expected_query_ids: list[str] | None = None,
    create_zip: bool = True,
) -> dict[str, str]:
    validate_predictions(predictions, expected_query_ids=expected_query_ids)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Standard dictionary JSON format (CIRR / Codabench standard)
    dict_payload = {p.query_id: p.ranked_image_ids for p in predictions}
    json_path = out / "results.json"
    json_path.write_text(
        json.dumps(dict_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. JSONL format (for line-oriented evaluators)
    jsonl_path = out / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for p in predictions:
            row = {"query_id": p.query_id, "candidate_ids": p.ranked_image_ids}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    paths = {"json": str(json_path), "jsonl": str(jsonl_path)}

    if create_zip:
        zip_path = out / "codabench_submission.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(json_path, arcname="results.json")
            zf.write(jsonl_path, arcname="results.jsonl")
        paths["zip"] = str(zip_path)

    return paths
