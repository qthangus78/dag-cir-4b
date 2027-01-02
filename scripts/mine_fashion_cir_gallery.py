"""Mine a 4,000-image FashionIQ gallery with BGE-VL-large and the fixed 1,000 train queries."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schemas import DatasetSplitGuard
from src.models.backbones import build_backbone
from src.models.param_auditor import PipelineComplianceAuditor

from import_fashion_cir import CATEGORIES, ImageStore, image_urls, write_json


def load(path: Path) -> object:
    return json.loads(path.read_bytes())


def image_pool(root: Path) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    DatasetSplitGuard.assert_trainable("FashionIQ", root)
    urls = image_urls(root)
    val = set().union(*(set(load(root / f"image_splits/split.{category}.val.json")) for category in CATEGORIES))
    train = {category: set(load(root / f"image_splits/split.{category}.train.json")) - val for category in CATEGORIES}
    return train, urls


def candidate_features(backbone, pool: list[str], store: ImageStore, output: Path, run_key: str,
                       batch_size: int) -> tuple[dict[str, str], np.ndarray, dict[str, str]]:
    chunks = [pool[i:i + 512] for i in range(0, len(pool), 512)]
    index_root = output / "embeddings" / run_key
    index_root.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    embeddings = []
    failures = {}

    def check(chunk: list[str]) -> tuple[list[str], list[str], dict[str, str]]:
        store.check(set(chunk))
        kept = [image_id for image_id in chunk if store.checked[image_id] is not None]
        rejected = {image_id: store.failures.get(image_id, "Missing published URL") for image_id in chunk
                    if store.checked[image_id] is None}
        return kept, [store.checked[image_id][0] for image_id in kept], rejected

    with ThreadPoolExecutor(max_workers=1) as prefetch:
        pending = None
        for i, chunk in enumerate(chunks):
            destination = index_root / f"{i:04d}.npz"
            if destination.is_file():
                with np.load(destination) as cached:
                    kept = cached["ids"].tolist()
                    digests = cached["hashes"].tolist()
                    vectors = cached["vectors"]
                    rejected = json.loads(cached["failures"].item())
            else:
                kept, digests, rejected = (pending or prefetch.submit(check, chunk)).result()
                if i + 1 < len(chunks) and not (index_root / f"{i + 1:04d}.npz").is_file():
                    pending = prefetch.submit(check, chunks[i + 1])
                else:
                    pending = None
                paths = [str(store.root / f"{image_id}.jpg") for image_id in kept]
                vectors = backbone.encode_images(paths, batch_size=batch_size)
                temporary = destination.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    np.savez(handle, ids=kept, hashes=digests, vectors=vectors, failures=json.dumps(rejected))
                temporary.replace(destination)
            fingerprints.update(zip(kept, digests, strict=True))
            embeddings.append(vectors)
            failures.update(rejected)
            print(f"FashionIQ BGE-VL candidates {i + 1}/{len(chunks)} chunks, {len(fingerprints)} encoded", flush=True)
    return fingerprints, np.concatenate(embeddings), failures


def mine(source: Path, baseline: Path, output: Path, config: Path, batch_size: int, download_workers: int) -> None:
    started = perf_counter()
    DatasetSplitGuard.assert_trainable("FashionIQ", baseline)
    retriever = yaml.safe_load(config.read_text(encoding="utf-8"))["retriever"]
    if retriever["backbone_name"] != "BAAI/BGE-VL-large":
        raise ValueError("Select the verified BAAI/BGE-VL-large configuration for this import.")
    # Native BGE mining skips the DAG head. Keep the effective retriever and cache key consistent with P0.
    if "dag_head" in retriever:
        retriever["dag_head"]["enabled"] = False
    queries = load(baseline / "train_queries.json")
    val_queries = load(baseline / "val_queries.json")
    old_images = load(baseline / "images.json")
    if len(queries) != 1000 or len({row["pair_id"] for row in queries}) != 1000:
        raise ValueError("Expected exactly 1,000 fixed training queries.")
    train, urls = image_pool(source)
    if any(not set((*row["reference_ids"], *row["positive_ids"])) <= train[row["category"]]
           for row in queries):
        raise ValueError("A FashionIQ query references an image outside its released train category.")
    universe = set().union(*train.values())
    pool = sorted(universe & urls.keys())
    DatasetSplitGuard.assert_no_eval_overlap("FashionIQ", pool)

    backbone = build_backbone(retriever, allow_fallback=False)
    dtype = str(next(backbone.torch_module.parameters()).dtype).removeprefix("torch.")
    auditor = PipelineComplianceAuditor()
    auditor.register_component("offline_gallery_mining", backbone.model_name, backbone.license_name,
                               backbone.declared_params, backbone.torch_module, dtype)
    revision = getattr(backbone.model.config, "_commit_hash", None)
    cache_key = sha256(json.dumps([retriever, revision, dtype, backbone.device, pool], sort_keys=True).encode()).hexdigest()[:16]
    provenance = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                  "configuration": str(config), "checkpoint_revision": revision, "batch_size": batch_size,
                  "device": backbone.device, "gpu": torch.cuda.get_device_name(0) if backbone.device == "cuda" else None,
                  "torch": torch.__version__, "compliance": auditor.to_dict(), "valid_for_submission": False,
                  "purpose": "external research dataset gallery mining"}
    write_json(output / "run_config.json", provenance)
    store = ImageStore(source / "image_cache", urls, download_workers)
    index_started = perf_counter()
    fingerprints, candidate_vectors, failures = candidate_features(backbone, pool, store, output, cache_key, batch_size)
    index_seconds = perf_counter() - index_started

    positions = {image_id: i for i, image_id in enumerate(fingerprints)}
    val_ids = {image_id for image_id, row in old_images.items() if row["original_split"] == "val"}
    val_hashes = {old_images[image_id]["pixel_sha256"] for image_id in val_ids}
    reference_paths = [str(baseline / old_images[row["reference_ids"][0]]["path"]) for row in queries]
    query_vectors = backbone.encode_native_composed(reference_paths, [row["caption"] for row in queries], batch_size=batch_size)
    lists = {}
    for category in CATEGORIES:
        gallery = sorted(value for value in train[category] & positions.keys()
                         if fingerprints[value] not in val_hashes)
        query_indexes = [i for i, row in enumerate(queries) if row["category"] == category]
        gallery_vectors = candidate_vectors[[positions[value] for value in gallery]]
        scores = query_vectors[query_indexes] @ gallery_vectors.T
        for i, score in zip(query_indexes, scores, strict=True):
            row = queries[i]
            reference = row["reference_ids"][0]
            ranked = []
            ranked_pixels = {old_images[reference]["pixel_sha256"]}
            for j in np.argsort(-score, kind="stable"):
                image_id = gallery[j]
                digest = fingerprints[image_id]
                if digest in ranked_pixels:
                    continue
                ranked_pixels.add(digest)
                ranked.append(image_id)
                if len(ranked) == 30:
                    break
            if len(ranked) != 30:
                raise RuntimeError(f"Insufficient eligible Top 30 images for {row['query_id']}")
            lists[row["query_id"]] = ranked

    targets = {value for row in queries for value in row["positive_ids"]}
    refs = {value for row in queries for value in row["reference_ids"]}
    references_and_targets = refs | targets
    gallery = set(targets)
    seen_pixels = {old_images[value]["pixel_sha256"] for value in references_and_targets} | val_hashes
    order = sorted(lists, key=lambda value: sha256(f"cs419:bge:gallery:{value}".encode()).digest())
    for rank in range(30):
        for query_id in order:
            value = lists[query_id][rank]
            if value in gallery:
                continue
            if value not in refs and fingerprints[value] in seen_pixels:
                continue
            gallery.add(value)
            seen_pixels.add(fingerprints[value])
            if len(gallery) == 4000:
                break
        if len(gallery) == 4000:
            break
    write_json(output / "top30_by_query.json", lists)
    if len(gallery) != 4000:
        raise RuntimeError(f"Top-30 round robin provides only {len(gallery)} distinct gallery images.")
    DatasetSplitGuard.assert_no_eval_overlap("FashionIQ", gallery | refs)

    images = {}
    for image_id in sorted(gallery | refs | val_ids):
        if image_id in old_images:
            item = old_images[image_id]
            src = baseline / item["path"]
        else:
            item = {"image_id": image_id, "path": f"images/{image_id}.jpg", "original_split": "train",
                    "categories": [category for category in CATEGORIES if image_id in train[category]],
                    "pixel_sha256": fingerprints[image_id], "source_url": urls[image_id][0]}
            src = store.root / f"{image_id}.jpg"
        target = output / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            target.hardlink_to(src)
        images[image_id] = item
    val_gallery = set(load(baseline / "val_gallery.json"))
    write_json(output / "images.json", images)
    write_json(output / "train_queries.json", queries)
    write_json(output / "val_queries.json", val_queries)
    write_json(output / "train_gallery.json", sorted(gallery))
    write_json(output / "val_gallery.json", sorted(val_gallery))
    write_json(output / "shared_gallery.json", sorted(gallery | val_gallery))
    statistics = {"pairs": len(queries), "train_gallery": len(gallery), "targets": len(targets),
                  "references": len(refs), "reference_only": len(refs - gallery), "shared_gallery": len(gallery | val_gallery),
                  "released_train_ids": len(universe), "ids_with_source_url": len(pool), "encoded_ids": len(fingerprints),
                  "candidate_failures": failures, "unique_files": len(images),
                  "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2) if backbone.device == "cuda" else None,
                  "index_current_run_sec": round(index_seconds, 2), "elapsed_current_run_sec": round(perf_counter() - started, 2)}
    write_json(output / "summary.json", statistics)
    print(json.dumps({key: value for key, value in statistics.items() if key != "candidate_failures"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/external_cir/sources/fashioniq"))
    parser.add_argument("--baseline", type=Path, default=Path("data/external_cir/fashion"))
    parser.add_argument("--output", type=Path, default=Path("data/external_cir/fashion_bge"))
    parser.add_argument("--config", type=Path, default=Path("configs/default_4b_pipeline.yaml"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--download-workers", type=int, default=24)
    args = parser.parse_args()
    mine(args.sources, args.baseline, args.output, args.config, args.batch_size, args.download_workers)
