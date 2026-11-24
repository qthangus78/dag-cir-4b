"""CLI Script: Autonomous CIR Inference, Evaluation & Codabench Submission Export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.evaluation.metrics import evaluate_predictions, format_metrics_markdown
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.submission.codabench_exporter import export_codabench_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous CIR retrieval & export.")
    parser.add_argument("--config", default="configs/default_4b_pipeline.yaml")
    parser.add_argument("--dataset-type", choices=["cirr", "pinpoint"], default="cirr")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--index-dir", default=None, help="Optional prebuilt index dir.")
    parser.add_argument("--output-dir", default="outputs/submission")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Debug only: allow local stand-in models when weights are missing. "
        "Output is marked NOT valid for submission.",
    )
    args = parser.parse_args()

    if args.dataset_type == "cirr":
        ds = CIRRDataset(args.data_dir, split=args.split, for_training=False)
    else:
        ds = PinPointEvalDataset(args.data_dir, for_training=False)

    # Strict by default: fail instead of silently using stand-in models (REQ CR-06).
    pipeline = AutonomousCIRPipeline(args.config, allow_local_fallback=args.allow_fallback)
    print("\n=== Parameter & License Compliance Audit (<= 4B Cap) ===")
    print(pipeline.auditor.to_markdown_table())

    if args.index_dir and Path(args.index_dir, "index_metadata.json").exists():
        pipeline.load_gallery_index(args.index_dir)
    else:
        pipeline.build_gallery_index(ds.corpus, save_dir=args.index_dir)

    predictions, diagnostics = pipeline.retrieve_batch(ds.queries, top_k=args.top_k)

    out_dir = Path(args.output_dir)
    sub_paths = export_codabench_submission(
        predictions=predictions,
        output_dir=out_dir,
        expected_query_ids=[q.query_id for q in ds.queries],
    )

    if ds.qrels:
        metrics = evaluate_predictions(predictions, ds.qrels)
        diagnostics["evaluation_metrics"] = metrics
        print("\n=== Retrieval Quality Metrics ===")
        print(format_metrics_markdown(metrics))

    diag_file = out_dir / "pipeline_diagnostics.json"
    diag_file.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    zip_path = Path(sub_paths["zip"])
    if pipeline.fallback_components:
        # Rename so a fallback run can never be uploaded by mistake.
        flagged = zip_path.with_name(zip_path.stem + ".FALLBACK_DO_NOT_SUBMIT.zip")
        zip_path.replace(flagged)
        zip_path = flagged
        print("\n[WARNING] Fallback models were used. This output is NOT a valid submission.")
    print(f"\n[Done] Submission exported to: {zip_path}")
    print(f"[Done] Diagnostics saved to:   {diag_file}")


if __name__ == "__main__":
    main()
