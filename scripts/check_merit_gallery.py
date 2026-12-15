"""Compare MERIT hard negatives with unjudged images in the same product category."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.merge_external_cir_train import pixel_hash, read_json, write_json
from src.data.schemas import DatasetSplitGuard
from src.models.backbones import build_backbone
from src.models.param_auditor import PipelineComplianceAuditor


def compare(queries: list[dict], gallery: list[str], images: dict, features: np.ndarray) -> dict:
    """For each negative, compare its best positive match to every eligible peer."""
    by_category: dict[str, set[str]] = defaultdict(set)
    index = {key: i for i, key in enumerate(gallery)}
    for key in gallery:
        by_category[images[key]["category"]].add(key)
    percentiles = []
    skipped = 0
    for row in queries:
        positives = row["gallery_positive_ids"]
        negatives = row["gallery_hard_negative_ids"]
        excluded = {images[key]["canonical_id"] for key in row["reference_ids"]}
        excluded.update(positives)
        excluded.update(negatives)
        scores = (features @ features[[index[key] for key in positives]].T).max(axis=1)
        for key in negatives:
            peers = by_category[images[key]["category"]] - excluded
            if not peers:
                skipped += 1
                continue
            baseline = scores[[index[i] for i in peers]]
            score = scores[index[key]]
            percentiles.append(float((np.sum(baseline < score) + 0.5 * np.sum(baseline == score)) / len(peers)))
    if not percentiles:
        raise ValueError("No eligible same-category comparisons")
    return {"query_count": len(queries), "gallery_count": len(gallery), "compared": len(percentiles),
            "no_peers": skipped, "median_percentile": float(np.median(percentiles)),
            "above_median": sum(p > 0.5 for p in percentiles), "top_decile": sum(p >= 0.9 for p in percentiles)}


def check(root: Path, output: Path, config: Path, batch_size: int) -> None:
    import torch

    DatasetSplitGuard.assert_trainable("MERIT multi", root)
    files = [root / f"train_{name}.json" for name in ("queries", "gallery", "images")]
    queries, gallery, images = map(read_json, files)
    DatasetSplitGuard.assert_no_eval_overlap("MERIT multi", images)
    paths = []
    for key in gallery:
        path = (root / images[key]["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected image path: {path}")
        paths.append(str(path))
    for folder in {Path(path).parent for path in paths}:
        DatasetSplitGuard.assert_trainable("MERIT multi", folder)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, actual in zip(gallery, pool.map(pixel_hash, paths), strict=True):
            if actual != images[key]["pixel_sha256"]:
                raise ValueError(f"Image changed: {key}")
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))["retriever"]
    encoder = build_backbone(settings, allow_fallback=False)
    auditor = PipelineComplianceAuditor()
    dtype = str(next(encoder.torch_module.parameters()).dtype).removeprefix("torch.")
    auditor.register_component("gallery_check", encoder.model_name, encoder.license_name,
                               encoder.declared_params, encoder.torch_module, dtype)
    run = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        "manifest_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        "config": str(config), "revision": getattr(encoder.model.config, "_commit_hash", None),
        "batch_size": batch_size, "device": encoder.device, "dtype": dtype,
        "gpu": torch.cuda.get_device_name(0) if encoder.device == "cuda" else None,
        "compliance": auditor.to_dict(), "model_mode": {"fallback_mode": False, "valid_for_submission": False},
        "purpose": "Image-only train gallery diagnostic",
    }
    started = perf_counter()
    features = encoder.encode_images(paths, batch_size=batch_size)
    run["index_seconds"] = perf_counter() - started
    run["results"] = compare(queries, gallery, images, features)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, run)
    print(json.dumps(run, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external_cir/merit_multi"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/merit_multi/gallery_check.json"))
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    check(args.root, args.output, Path("configs/p0_native_rerank.yaml"), args.batch_size)
