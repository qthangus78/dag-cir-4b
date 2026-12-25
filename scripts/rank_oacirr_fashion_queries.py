"""Mine OACIRR Fashion candidates from the reference image and modification text."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import yaml

from scripts.import_oacirr_fashion import (
    ARCHIVE_HASH, EVAL, OUTPUT, REVISION, SOURCE, digest, evaluation_overlap, load_image,
)
from scripts.merge_external_cir_train import read_json, write_json
from src.data.schemas import DatasetSplitGuard
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.shared_qwen import QwenEmbeddingBackbone


WORK = Path("artifacts/oacirr_fashion_220/query_aware")
DESTINATION = Path("data/external_cir/oacirr_fashion_val_220_query_aware")
IMAGE_PREFIX = "oacirr:fashion:val:"


def rank(args: argparse.Namespace) -> None:
    started = perf_counter()
    for path in (args.archive.parent, SOURCE, OUTPUT, args.output):
        DatasetSplitGuard.assert_trainable("OACIRR Fashion query-aware mining", path)
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("OACIRR archive differs from the pinned source")
    paths = {IMAGE_PREFIX + key: value.removeprefix("./")
             for key, value in read_json(SOURCE / "split.val.json").items()}
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion source", paths)
    queries = read_json(OUTPUT / "queries_train.json")
    required = {key for row in queries for field in ("reference_ids", "positive_ids",
                                                    "hard_negative_ids") for key in row[field]}
    reference_ids = {key for row in queries for key in row["reference_ids"]}
    protocol_ids = {key for row in queries for field in ("reference_ids", "original_positive_ids",
                                                        "source_hard_negative_ids") for key in row[field]}
    repeats = set()
    fingerprints = {}
    with ZipFile(args.archive) as archive, ThreadPoolExecutor(max_workers=8) as pool:
        def fingerprint(path: str) -> tuple[tuple[int, int], str]:
            image = load_image(archive.read(path))
            return image.size, digest(image)

        fingerprints = dict(zip(paths, pool.map(fingerprint, paths.values()), strict=True))
        excluded = evaluation_overlap(fingerprints, EVAL)
        canonical = set()
        for key in sorted(paths, key=lambda key: ("/candidate_expansion/" in paths[key], key)):
            code = fingerprints[key][1]
            if code not in excluded and code not in repeats:
                repeats.add(code)
                canonical.add(key)
        if not required <= canonical:
            raise ValueError("Previously labeled images differ from the allowed canonical pool")
        outside = sorted(key for key in canonical if "/candidate_expansion/" in paths[key])
        temp_images = args.archive.parent / "candidate_images"
        temp_images.mkdir(exist_ok=True)
        local_paths = {}
        for key in sorted(required | set(outside)):
            path = temp_images / (key.removeprefix(IMAGE_PREFIX) + ".jpg")
            path.write_bytes(archive.read(paths[key]))
            local_paths[key] = path
    print(f"Prepared {len(outside)} expansion candidates and {len(reference_ids)} reference images", flush=True)

    from torch import cuda

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["retriever"]
    config.update(cache_dir=str(args.cache), max_pixels=args.max_pixels, text_max_length=512,
                  image_loader_workers=6, device=args.device,
                  dtype="bfloat16" if args.device == "cuda" else "float32")
    model = QwenEmbeddingBackbone(config)
    auditor = PipelineComplianceAuditor()
    auditor.register_component("offline_dataset_mining", model.model_name, model.license_name,
                               model.declared_params, model.torch_module, config["dtype"])
    print(f"Loaded {auditor.total_parameters} parameters on {args.device}", flush=True)
    if args.device == "cuda":
        cuda.reset_peak_memory_stats()
    indexed = perf_counter()
    vectors = []
    for start in range(0, len(outside), 192):
        paths_batch = [str(local_paths[key]) for key in outside[start:start + 192]]
        vectors.append(model.encode_images(paths_batch, batch_size=args.batch_size))
        print(f"Indexed {min(start + 192, len(outside))}/{len(outside)} images", flush=True)
    index_seconds = perf_counter() - indexed
    query_started = perf_counter()
    inputs = [([str(local_paths[key]) for key in row["reference_ids"]], row["modification_text"])
              for row in queries]
    composed = model.encode_queries(inputs, batch_size=args.batch_size)
    scores = composed @ np.concatenate(vectors).T
    if not np.isfinite(scores).all():
        raise ValueError("Query/image similarities must be finite")
    order = np.argsort(-scores, axis=1, kind="stable")
    query_seconds = perf_counter() - query_started
    chosen = set(required)
    rankings = []
    old_pairs = {(row["query_id"], key) for row in queries for key in row["top4_outside_ids"]}
    for query, ranked, similarities in zip(queries, order, scores, strict=True):
        ineligible = set(query["reference_ids"] + query["original_positive_ids"] + query["hard_negative_ids"])
        hits = [{"image_id": outside[index], "score": float(similarities[index])}
                for index in ranked if outside[index] not in ineligible][:4]
        if len(hits) != 4:
            raise ValueError(f"Too few review candidates for {query['query_id']}")
        chosen.update(item["image_id"] for item in hits)
        rankings.append({"query_id": query["query_id"], "candidates": hits})
    review_pairs = {(r["query_id"], h["image_id"]) for r in rankings for h in r["candidates"]}
    mandatory = len(chosen)
    if mandatory > args.gallery_size or len(required | set(outside)) < args.gallery_size:
        raise ValueError("Requested gallery cannot fit the ranked shortlist")
    for column in order.T:
        for index in column:
            if len(chosen) == args.gallery_size:
                break
            chosen.add(outside[index])
        if len(chosen) == args.gallery_size:
            break
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion reselected gallery", chosen)
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    if {p.name for p in images.glob("*.jpg")} - {local_paths[key].name for key in chosen}:
        raise ValueError("Output contains a different gallery; use a clean destination")
    corpus = []
    for key in sorted(chosen):
        file = local_paths[key]
        shutil.copyfile(file, images / file.name)
        corpus.append({"image_id": key, "image_path": f"images/{file.name}", "metadata": {
            "source": "OACIRR Fashion", "upstream": "DeepFashion2", "source_path": paths[key],
            "source_id": key.removeprefix(IMAGE_PREFIX), "pixel_sha256": fingerprints[key][1],
        }})
    shutil.copyfile(OUTPUT / "LICENSE_OACIRR", args.output / "LICENSE_OACIRR")
    write_json(args.output / "corpus_train.json", corpus)
    write_json(args.output / "composed_rankings.json", rankings)
    summary = {
        "source_revision": REVISION, "source_archive_sha256": ARCHIVE_HASH, "original_split": "val",
        "queries": len(queries), "images": len(corpus), "unique_pixel_hashes": len(chosen),
        "source_protocol_images": len(protocol_ids), "required_before_review": len(required),
        "ranked_pool_images": len(outside), "images_through_top4": mandatory,
        "gallery_fill_images": len(chosen) - mandatory,
        "top4_candidate_pairs": len(review_pairs), "pairs_previously_reviewed": len(review_pairs & old_pairs),
        "model": model.model_name, "model_revision": model.revision, "audit": auditor.to_dict(),
        "device": args.device, "dtype": config["dtype"], "batch_size": args.batch_size,
        "max_pixels": args.max_pixels, "instruction": model.instruction, "gallery_instruction": model.default_instruction,
        "index_seconds": round(index_seconds, 3), "query_encoding_and_ranking_seconds": round(query_seconds, 3),
        "total_seconds": round(perf_counter() - started, 3),
        "cuda_peak_allocated_bytes": cuda.max_memory_allocated() if args.device == "cuda" else None,
        "fallback_mode": False, "valid_for_submission": False,
    }
    write_json(args.output / "summary.json", summary)
    print(summary, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=WORK / "val.zip")
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--config", type=Path, default=Path("configs/shared_qwen_huy_phuc.yaml"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-pixels", type=int, default=65536)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--gallery-size", type=int, default=1600)
    rank(parser.parse_args())


if __name__ == "__main__":
    main()
