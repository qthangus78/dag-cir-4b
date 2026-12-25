"""CLI Script: Build Offline Gallery Vector Index & Log Indexing Cost Separately."""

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
from src.models.shared_qwen import shared_qwen_enabled
from src.pipeline.cir_pipeline import DEFAULT_CONFIG_PATH, AutonomousCIRPipeline
from src.submission.config_trace import load_traced_config


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline CIR vector index.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Pipeline YAML (default: %(default)s).")
    parser.add_argument("--dataset-type", choices=["cirr", "pinpoint"], default="cirr")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--output-dir", default="artifacts/index")
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Debug only: allow local stand-in models when weights are missing. "
        "Output is marked NOT valid for submission.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    if args.dataset_type == "cirr":
        ds = CIRRDataset(args.data_dir, split=args.split, for_training=False)
    else:
        ds = PinPointEvalDataset(args.data_dir, for_training=False)

    cfg, trace = load_traced_config(args.config)
    pipeline = AutonomousCIRPipeline(
        cfg, allow_local_fallback=args.allow_fallback, load_reranker=not shared_qwen_enabled(cfg)
    )
    print(f"[Index] Building offline index for {len(ds.corpus)} images...")
    stats = pipeline.build_gallery_index(ds.corpus, save_dir=args.output_dir)
    (Path(args.output_dir) / "index_config.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    print("\n=== Offline Indexing Cost (Report Separately per Slide 8) ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
