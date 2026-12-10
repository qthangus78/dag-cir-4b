"""Freeze an independent CIRR train image-group audit without running a teacher."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cirr_dataset import CIRRDataset
from src.data.group_holdout import contexts, file_sha, make_manifest, method_for
from scripts.benchmark_cirr_teacher import PROMPTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/teacher_group_audit.yaml")
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = ROOT / config["selection_manifest"]
    if output.exists():
        raise FileExistsError("Frozen audit exists; never overwrite it after inspection")
    dataset = CIRRDataset(args.data_dir, split="train", for_training=True)
    ctx = contexts(dataset)
    exposures: set[str] = set()
    sources = []
    calibration = []
    def collect(rows: list[dict]) -> None:
        for row in rows:
            qid = str(row["query_id"])
            if qid not in ctx:
                raise ValueError(f"Unknown train query in development history: {qid}")
            exposures.update(ctx[qid])
            exposures.update(row.get("reference_ids", []))
            if row.get("candidate_id"):
                exposures.add(row["candidate_id"])
            exposures.update(c["image_id"] for c in row.get("candidates", []))
    for folder in sorted((ROOT / "outputs").iterdir()):
        if folder.is_dir() and folder.name.startswith(("teacher_", "cirr_autolabel_", "cirr_diagnostic_")):
            for name in ("judgments.jsonl", "candidates.jsonl", "pseudo_labels.jsonl"):
                path = folder / name
                if path.is_file():
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    collect(rows)
                    sources.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha(path), "rows": len(rows)})
    for archive in sorted((ROOT / "kaggle_results").glob("*.zip")):
        with zipfile.ZipFile(archive) as stream:
            names = [n for n in stream.namelist() if n.endswith("/judgments.jsonl")]
            for name in names:
                rows = [json.loads(line) for line in stream.read(name).decode("utf-8").splitlines() if line.strip()]
                collect(rows)
                calibration = [{k: row[k] for k in ("query_id", "candidate_id", "known_label")} for row in rows[:16]]
            sources.append({"path": archive.relative_to(ROOT).as_posix(), "sha256": file_sha(archive)})
    if not sources or len(calibration) < 16:
        raise ValueError("Need recorded development history and 16 known calibration pairs")
    hashes = {}
    root = args.data_dir.resolve()
    for index, item in enumerate(dataset.corpus, 1):
        path = Path(item.image_path).resolve()
        path.relative_to(root)
        hashes[item.image_id] = file_sha(path)
        if index % 1000 == 0:
            print(f"[hash] {index}/{len(dataset.corpus)} train images", flush=True)
    annotations = json.loads((root / "captions/cap.rc2.train.json").read_text(encoding="utf-8"))
    soft = {str(row["pairid"]): sorted(row.get("target_soft", {})) for row in annotations}
    manifest = make_manifest(dataset, exposures, hashes, soft, args.groups, args.seed,
                             method_for(config, "rtx6000_32b_bf16", PROMPTS[config["prompt_version"]]), calibration)
    manifest["metadata_sha256"] = {name: file_sha(root / name) for name in
                                   ("captions/cap.rc2.train.json", "image_splits/split.rc2.train.json")}
    manifest["development_sources"] = sources
    manifest["history_limit"] = "Excludes all available recorded inputs; missing/unrecorded runs and semantic near-duplicates cannot be certified."
    manifest["frozen_batch_policy"] = config["batch_policy"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    config["selection_manifest_sha256"] = file_sha(output)
    args.config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    counts = {"queries": len(manifest["pairs"]) // 2, "pairs": len(manifest["pairs"]),
              "all_train_components": len(set(manifest["component_by_image"].values())),
              "excluded_components": len(manifest["excluded_components"]),
              "development_images": len(manifest["development_image_ids"]),
              "reserved_images": len(manifest["reserved_image_ids"]),
              "reserved_queries": len(manifest["reserved_query_ids"]),
              "manifest_sha256": config["selection_manifest_sha256"], "sources": len(sources)}
    (ROOT / "outputs/teacher_group_audit_preparation.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
