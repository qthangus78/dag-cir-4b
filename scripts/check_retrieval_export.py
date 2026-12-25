"""Validate the Codabench public-test ZIP against the phase queries and gallery."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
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
from src.submission.config_trace import has_config_trace
from src.submission.codabench_exporter import (
    SUBMISSION_CSV,
    SUBMISSION_HEADER,
    SubmissionFormatError,
    read_phase_query_ids,
    validate_predictions,
)


def _unique_strings(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise SubmissionFormatError(f"{field} must be a nonempty array of ID strings.")
    if len(value) != len(set(value)):
        raise SubmissionFormatError(f"{field} contains duplicate IDs.")
    return value


def _read_submission(zip_path: Path) -> list[QueryPrediction]:
    with ZipFile(zip_path) as archive:
        if archive.namelist() != [SUBMISSION_CSV]:
            raise SubmissionFormatError("Expected only submission.csv at the ZIP root.")
        content = archive.read(SUBMISSION_CSV).decode("utf-8")
    rows = csv.reader(StringIO(content, newline=""), strict=True)
    if next(rows, None) != list(SUBMISSION_HEADER):
        raise SubmissionFormatError("submission.csv must have the exact header input_id,image_ids.")
    predictions: list[QueryPrediction] = []
    for row in rows:
        if len(row) != 2:
            raise SubmissionFormatError(f"submission.csv row {rows.line_num} must have two columns.")
        input_id, encoded_ids = row
        image_ids = json.loads(encoded_ids)
        if not isinstance(image_ids, list):
            raise SubmissionFormatError(f"Candidates for {input_id!r} must be a JSON array.")
        predictions.append(QueryPrediction(query_id=input_id, ranked_image_ids=image_ids))
    return predictions


def check_export(
    zip_path: Path, diagnostics: dict[str, Any], expected_query_ids: list[str], gallery_ids: list[str]
) -> tuple[int, int]:
    if zip_path.name.endswith("_DO_NOT_SUBMIT.zip"):
        raise SubmissionFormatError("The ZIP is marked DO_NOT_SUBMIT.")
    mode = diagnostics.get("model_mode", {})
    if mode.get("valid_for_submission") is not True or mode.get("fallback_mode") is not False:
        raise SubmissionFormatError("Diagnostics flag this run as invalid for submission.")
    if not has_config_trace(diagnostics.get("run_config", {})):
        raise SubmissionFormatError("Missing or inconsistent pipeline YAML trace in run_config.")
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
    # A local index stores raw IDs. A phase index already includes the namespace.
    for dataset, prefix in (("cirr", "cirr:val:q:"), ("pinpoint", "pinpoint:q:")):
        if all(q.startswith(prefix) for q in expected_query_ids):
            namespace = f"{dataset}:img:"
            if not any(i.startswith(namespace) for i in gallery):
                gallery = {namespace + i for i in gallery}
            break
    predictions = _read_submission(zip_path)
    validate_predictions(predictions, expected_query_ids=expected_query_ids, min_k=0)
    for pred in predictions:
        outside = set(pred.ranked_image_ids) - gallery
        if outside:
            raise SubmissionFormatError(f"Query {pred.query_id!r} contains IDs outside the gallery: {sorted(outside)[:3]}.")
    return len(predictions), total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, help="Defaults to pipeline_diagnostics.json beside the ZIP.")
    query_source = parser.add_mutually_exclusive_group(required=True)
    query_source.add_argument("--queries-csv", type=Path, help="Official queries.csv for this phase.")
    query_source.add_argument("--query-ids", type=Path, help="Local check using a JSON array of query IDs.")
    parser.add_argument("--index-dir", type=Path, required=True, help="Index built for the phase's gallery.")
    args = parser.parse_args(argv)
    try:
        diagnostics = json.loads((args.diagnostics or args.zip.with_name("pipeline_diagnostics.json")).read_bytes())
        expected = (
            read_phase_query_ids(args.queries_csv) if args.queries_csv
            else json.loads(args.query_ids.read_bytes())
        )
        gallery = json.loads((args.index_dir / "index_metadata.json").read_bytes())["image_ids"]
        count, params = check_export(args.zip, diagnostics, expected, gallery)
    except (BadZipFile, csv.Error, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    source = "phase queries.csv" if args.queries_csv else "local query IDs"
    trace = diagnostics["run_config"]
    print(f"Pipeline YAML: {trace['config_path']} (SHA-256 {trace['config_sha256']})")
    print(f"Codabench ZIP preflight passed ({source}): {count} queries, {params:,} audited parameters.")


if __name__ == "__main__":
    main()
