"""Validate rankings and export the CS419 training/public-test CSV and ZIP."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import zipfile

from src.data.schemas import QueryPrediction


SUBMISSION_CSV = "submission.csv"
SUBMISSION_HEADER = ("input_id", "image_ids")


class SubmissionFormatError(ValueError):
    """Raised when predictions violate CS419 / Codabench submission conventions."""


def phase_query_id(query_id: str, dataset: str) -> str:
    """Map a local ID using the phase conventions verified in requirements Q6."""
    if dataset == "cirr":
        return f"cirr:val:q:{query_id}"
    number = query_id.removeprefix("query_")
    if dataset != "pinpoint" or len(number) != 5 or not number.isascii() or not number.isdigit():
        raise SubmissionFormatError(f"Unknown {dataset} phase query ID: {query_id!r}")
    return f"pinpoint:q:{number}"


def phase_predictions(predictions: list[QueryPrediction], dataset: str) -> list[QueryPrediction]:
    """Validate local scores first. Only the IDs in the export copy change."""
    validate_predictions(predictions, min_k=0)
    return [
        QueryPrediction(phase_query_id(p.query_id, dataset), [f"{dataset}:img:{i}" for i in p.ranked_image_ids])
        for p in predictions
    ]


def read_phase_query_ids(queries_csv: Path) -> list[str]:
    """Read input IDs verbatim from the phase's queries.csv."""
    with queries_csv.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, strict=True)
        if (reader.fieldnames or []).count("input_id") != 1:
            raise SubmissionFormatError("queries.csv must have exactly one input_id column.")
        ids: list[str] = []
        for row in reader:
            input_id = row["input_id"]
            if not input_id:
                raise SubmissionFormatError(f"queries.csv row {reader.line_num} has an empty input_id.")
            ids.append(input_id)
    if not ids or len(ids) != len(set(ids)):
        raise SubmissionFormatError("queries.csv must contain nonempty and unique input IDs.")
    return ids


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
        if not isinstance(pred.query_id, str) or not pred.query_id:
            raise SubmissionFormatError("Prediction query IDs must be nonempty strings.")
        if pred.query_id in seen_qids:
            raise SubmissionFormatError(f"Duplicate query_id '{pred.query_id}'.")
        seen_qids.add(pred.query_id)

        k = len(pred.ranked_image_ids)
        if not (min_k <= k <= max_k):
            raise SubmissionFormatError(
                f"Query '{pred.query_id}' has {k} candidate IDs; "
                f"CS419 requires {min_k} <= K <= {max_k}."
            )
        if any(not isinstance(image_id, str) or not image_id for image_id in pred.ranked_image_ids):
            raise SubmissionFormatError(f"Query '{pred.query_id}' has an invalid image ID.")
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
    *,
    do_not_submit: str | None = None,
) -> dict[str, str]:
    validate_predictions(predictions, expected_query_ids=expected_query_ids, min_k=0)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Keep the JSON sidecars available to the local explorer and analysis tools.
    dict_payload = {p.query_id: p.ranked_image_ids for p in predictions}
    json_path = out / "results.json"
    json_path.write_text(
        json.dumps(dict_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    jsonl_path = out / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for p in predictions:
            row = {"query_id": p.query_id, "candidate_ids": p.ranked_image_ids}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = out / SUBMISSION_CSV
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(SUBMISSION_HEADER)
        for prediction in predictions:
            writer.writerow((prediction.query_id, json.dumps(prediction.ranked_image_ids, ensure_ascii=False)))

    paths = {"json": str(json_path), "jsonl": str(jsonl_path), "csv": str(csv_path)}

    if create_zip:
        suffix = f".{do_not_submit}_DO_NOT_SUBMIT" if do_not_submit else ""
        zip_path = out / f"codabench_submission{suffix}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, arcname=SUBMISSION_CSV)
        paths["zip"] = str(zip_path)

    return paths
