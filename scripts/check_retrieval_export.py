"""Validate the current repo ZIP against independent query and gallery inventories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.schemas import QueryPrediction
from src.models.param_auditor import PipelineComplianceAuditor
from src.submission.codabench_exporter import SubmissionFormatError, validate_predictions


def _unique_strings(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise SubmissionFormatError(f"{field} must be a nonempty array of ID strings.")
    if len(value) != len(set(value)):
        raise SubmissionFormatError(f"{field} contains duplicate IDs.")
    return value


def _unique_dict(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise SubmissionFormatError("Duplicate JSON key in results.json.")
    return data


def check_export(
    zip_path: Path, diagnostics: dict[str, Any], expected_query_ids: list[str], gallery_ids: list[str]
) -> tuple[int, int]:
    if zip_path.name.endswith("_DO_NOT_SUBMIT.zip"):
        raise SubmissionFormatError("The ZIP is marked DO_NOT_SUBMIT.")
    mode = diagnostics.get("model_mode", {})
    if mode.get("valid_for_submission") is not True or mode.get("fallback_mode") is not False:
        raise SubmissionFormatError("Diagnostics flag this run as invalid for submission.")
    audit = diagnostics.get("compliance_audit", {})
    total = audit.get("total_parameters")
    if (
        audit.get("compliant") is not True
        or not isinstance(total, int)
        or not 0 < total <= PipelineComplianceAuditor.MAX_BUDGET
        or not audit.get("components")
        or any(component.get("counted_mode") != "exact_pytorch" for component in audit["components"])
    ):
        raise SubmissionFormatError("Diagnostics require a compliant, exact PyTorch model audit.")

    expected_query_ids = _unique_strings(expected_query_ids, "Expected query IDs")
    gallery = set(_unique_strings(gallery_ids, "Gallery IDs"))
    with ZipFile(zip_path) as archive:
        if sorted(archive.namelist()) != ["results.json", "results.jsonl"]:
            raise SubmissionFormatError("Expected exactly results.json and results.jsonl at the ZIP root.")
        results = json.loads(archive.read("results.json"), object_pairs_hook=_unique_dict)
        if not isinstance(results, dict):
            raise SubmissionFormatError("results.json must map query IDs to ranked lists.")
        rows = [json.loads(line) for line in archive.read("results.jsonl").splitlines()]
    predictions = [
        QueryPrediction(query_id=qid, ranked_image_ids=_unique_strings(ids, f"Candidates for {qid}"))
        for qid, ids in results.items()
    ]
    validate_predictions(predictions, expected_query_ids=expected_query_ids)
    if rows != [{"query_id": p.query_id, "candidate_ids": p.ranked_image_ids} for p in predictions]:
        raise SubmissionFormatError("results.jsonl does not match results.json.")
    for pred in predictions:
        outside = set(pred.ranked_image_ids) - gallery
        if outside:
            raise SubmissionFormatError(f"Query {pred.query_id!r} contains IDs outside the gallery: {sorted(outside)[:3]}.")
    return len(predictions), total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, help="Defaults to pipeline_diagnostics.json beside the ZIP.")
    parser.add_argument("--query-ids", type=Path, required=True, help="Expected query IDs as a JSON array.")
    parser.add_argument("--index-dir", type=Path, required=True, help="Gallery index directory.")
    args = parser.parse_args(argv)
    try:
        diagnostics = json.loads((args.diagnostics or args.zip.with_name("pipeline_diagnostics.json")).read_bytes())
        expected = json.loads(args.query_ids.read_bytes())
        gallery = json.loads((args.index_dir / "index_metadata.json").read_bytes())["image_ids"]
        count, params = check_export(args.zip, diagnostics, expected, gallery)
    except (BadZipFile, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    print(f"Preflight passed for the repo ZIP format: {count} queries, {params:,} audited parameters.")


if __name__ == "__main__":
    main()
