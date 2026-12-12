"""Encode and score the complete CIRR train and validation artifacts."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import CorpusItem, DatasetSplitGuard, QueryPrediction
from src.evaluation.metrics import CS419_CUTOFF_WEIGHTS, evaluate_predictions
from src.models.shared_qwen import QwenEmbeddingBackbone
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import fuse_record
from src.submission.codabench_exporter import validate_predictions

CIRR_COUNTS = {"train": 16_939, "val": 2_297}
VAL_QUERY_COUNT = 4_181
TOP_K = max(CS419_CUTOFF_WEIGHTS)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_gallery(root: Path, split: str) -> tuple[list[CorpusItem], str]:
    DatasetSplitGuard.assert_trainable("CIRR", root)
    split_path = root / "image_splits" / f"split.rc2.{split}.json"
    contents = split_path.read_bytes()
    paths: dict[str, str] = json.loads(contents)
    if len(paths) != CIRR_COUNTS[split]:
        raise ValueError(f"CIRR {split} requires {CIRR_COUNTS[split]:,} gallery images, found {len(paths):,}.")
    DatasetSplitGuard.assert_no_eval_overlap(f"CIRR/{split}", paths)
    bases = (root, root.parent, root / "img_raw", root.parent / "img_raw")
    rel_paths = {image_id: rel.removeprefix("./") for image_id, rel in paths.items()}
    image_root = next((base for base in bases if all((base / rel).is_file() for rel in rel_paths.values())), None)
    if image_root is None:
        raise FileNotFoundError(f"Could not resolve every image in CIRR {split} under {root}.")
    corpus = [CorpusItem(image_id, str((image_root / rel).resolve())) for image_id, rel in rel_paths.items()]
    return corpus, hashlib.sha256(contents).hexdigest()


def write_metrics(out: Path, report: dict[str, dict[str, float]]) -> None:
    write_json(out / "metrics.json", report)
    metric_keys = [f"{name}@{k}" for k in CS419_CUTOFF_WEIGHTS for name in ("mAP", "Recall")]
    metric_keys.append("Overall_Score")
    with (out / "retrieval_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Metric", *report])
        for key in metric_keys:
            name = "overall_score" if key == "Overall_Score" else key
            writer.writerow([name, *(f"{row[key]:.6f}" for row in report.values())])
    print((out / "retrieval_scores.csv").read_text(encoding="utf-8"), flush=True)


def write_line(stream: Any, row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def run_benchmark(root: Path, work: Path, config: dict[str, Any], provenance: dict[str, Any],
                  *, query_batch_size: int) -> Path:
    import torch
    import transformers

    total_started = time.perf_counter()
    gpu = torch.cuda.get_device_properties(0)
    if "RTX PRO 6000" not in gpu.name.upper() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"Expected RTX PRO 6000 with native BF16, got {gpu.name}.")
    print(f"GPU {gpu.name}, {gpu.total_memory / 2**30:.2f} GiB, BF16", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    galleries = {split: load_gallery(root, split) for split in ("val", "train")}
    ds = CIRRDataset(root, split="val", for_training=False)
    val_paths = {item.image_id: item.image_path for item in galleries["val"][0]}
    queries = sorted(ds.queries, key=lambda query: query.query_id)
    query_ids = [query.query_id for query in queries]
    if len(set(query_ids)) != VAL_QUERY_COUNT or len(query_ids) != VAL_QUERY_COUNT or ds.qrels.keys() != set(query_ids):
        raise ValueError("CIRR val must have 4,181 unique queries and a target for every query.")
    if any(not qrel.positive_ids or not qrel.positive_ids <= val_paths.keys() for qrel in ds.qrels.values()):
        raise ValueError("CIRR val targets must belong to the validation gallery.")
    queries = [replace(query, reference_paths=[val_paths[i] for i in query.reference_ids]) for query in queries]
    print(f"CIRR train {len(galleries['train'][0]):,} images, val {len(val_paths):,} images and {len(queries):,} queries", flush=True)

    started = time.perf_counter()
    pipeline = AutonomousCIRPipeline(config, allow_local_fallback=False)
    audit = pipeline.auditor.to_dict()
    if (
        not isinstance(pipeline.backbone, QwenEmbeddingBackbone) or pipeline.fallback_components
        or audit["total_parameters"] != 3_536_942_080 or not audit["compliant"]
        or len(audit["components"]) != 4
        or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"])
    ):
        raise RuntimeError("Shared Qwen failed the exact parameter audit.")
    print(pipeline.auditor.to_markdown_table(), flush=True)
    model_load_sec = time.perf_counter() - started
    manifest = {
        **provenance, "config": config, "backbone_signature": pipeline.backbone_signature,
        "query_batch_size": query_batch_size, "torch": str(torch.__version__),
        "transformers": transformers.__version__, "gpu": gpu.name, "gpu_memory_gib": round(gpu.total_memory / 2**30, 2),
        "gallery_split_sha256": {split: sha for split, (_, sha) in galleries.items()},
        "val_captions_sha256": hashlib.sha256((root / "captions/cap.rc2.val.json").read_bytes()).hexdigest(),
        "compliance_audit": audit, "fallback_mode": False, "valid_for_submission": False,
        "purpose": "CIRR development benchmark",
    }
    write_json(work / "manifest.json", manifest)
    gallery_stats = {}
    for split in ("train", "val"):
        corpus, _ = galleries[split]
        index_dir = work / "gallery" / split
        print(f"Encoding CIRR {split} gallery ({len(corpus):,} images)", flush=True)
        torch.cuda.reset_peak_memory_stats()
        stats = pipeline.build_gallery_index(corpus, save_dir=index_dir)
        gallery_stats[split] = {**stats, "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        write_json(work / "gallery_profile.json", gallery_stats)
        print(gallery_stats[split], flush=True)

    query_dir = work / "queries"
    query_dir.mkdir(exist_ok=True)
    print(f"Encoding {len(queries):,} CIRR val queries", flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    vectors = pipeline.backbone.encode_queries([(q.reference_paths, q.modification_text) for q in queries], query_batch_size)
    query_encode_sec = time.perf_counter() - started
    if vectors.shape != (VAL_QUERY_COUNT, pipeline.backbone.embed_dim) or not np.isfinite(vectors).all():
        raise ValueError("Validation query embeddings are incomplete or non-finite.")
    np.save(query_dir / "val_embeddings.npy", vectors, allow_pickle=False)
    write_json(query_dir / "val_query_ids.json", query_ids)
    query_profile = {"count": len(queries), "embedding_dim": vectors.shape[1], "dtype": str(vectors.dtype),
                     "seconds": round(query_encode_sec, 4), "qps": round(len(queries) / query_encode_sec, 3),
                     "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    write_json(work / "query_profile.json", query_profile)
    print(query_profile, flush=True)

    rankings_dir = work / "rankings"
    rankings_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    records = [pipeline.run_stage1(query, top_k=TOP_K, query_embedding=vector)
               for query, vector in zip(queries, vectors, strict=True)]
    stage1_search_sec = time.perf_counter() - started
    stage1 = [QueryPrediction(record.query_id, record.candidate_ids[:TOP_K]) for record in records]
    validate_predictions(stage1, query_ids, min_k=TOP_K)
    with (rankings_dir / "stage1.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            write_line(output, {"query_id": record.query_id, "image_ids": record.candidate_ids[:TOP_K],
                                "cosine_scores": record.stage1_scores[:TOP_K]})
    scores = {"stage1": evaluate_predictions(stage1, ds.qrels, precision=6)}
    write_metrics(work, scores)

    final_predictions = []
    verifier_predictions = []
    pipeline.profiler.start_session()
    with (rankings_dir / "stage2.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        for number, record in enumerate(records, 1):
            start = time.perf_counter()
            probabilities, count, route = pipeline.rerank_record(record)
            if probabilities.keys() != set(record.candidate_ids[:TOP_K]):
                raise ValueError(f"Stage 2 must score all Stage 1 candidates for {record.query_id}.")
            verifier_ids = sorted(record.candidate_ids, key=probabilities.__getitem__, reverse=True)
            fused = fuse_record(record, probabilities, config["fusion"], TOP_K)
            ranked_ids = [candidate.image_id for candidate in fused]
            latency_ms = (time.perf_counter() - start) * 1000
            pipeline.profiler.record_query(latency_ms, count)
            final_predictions.append(QueryPrediction(record.query_id, ranked_ids))
            verifier_predictions.append(QueryPrediction(record.query_id, verifier_ids))
            write_line(output, {"query_id": record.query_id, "image_ids": ranked_ids, "verifier_ranked_ids": verifier_ids,
                                "candidates": [asdict(candidate) for candidate in fused], "route": route,
                                "rerank_fusion_ms": round(latency_ms, 4)})
            if number == 1 or number % 50 == 0 or number == len(records):
                print(f"Stage 2 {number:,}/{len(records):,} · {latency_ms / 1000:.3f} s/query", flush=True)
    performance = pipeline.profiler.end_session()
    validate_predictions(final_predictions, query_ids, min_k=TOP_K)
    validate_predictions(verifier_predictions, query_ids, min_k=TOP_K)
    scores["stage2_verifier"] = evaluate_predictions(verifier_predictions, ds.qrels, precision=6)
    scores["stage2_fused"] = evaluate_predictions(final_predictions, ds.qrels, precision=6)
    write_metrics(work, scores)
    write_json(work / "benchmark.json", {
        "model_load_seconds": round(model_load_sec, 4), "offline_gallery": gallery_stats,
        "val_query_encoding": query_profile, "val_stage1_search_seconds": round(stage1_search_sec, 4),
        "val_rerank_and_fusion": performance, "wall_seconds_before_packaging": round(time.perf_counter() - total_started, 4),
    })

    archive_path = work.parent / "cirr_shared_qwen_benchmark.zip"
    temporary = archive_path.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file in sorted(work.rglob("*")):
            if file.is_file():
                archive.write(file, arcname=file.relative_to(work).as_posix())
    temporary.replace(archive_path)
    print(f"Download {archive_path} ({archive_path.stat().st_size / 2**20:.1f} MiB)", flush=True)
    return archive_path
