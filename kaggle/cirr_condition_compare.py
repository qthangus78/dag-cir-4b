"""Compare the holistic verifier with per-condition verification on all CIRR val queries.

Called from the RTX notebook written by kaggle/build_cirr_condition_compare.py. One
run indexes the CIRR val gallery, keeps the Stage 1 top 50 of every val query and
verifies it with the clause splitter configuration. The raw holistic and
per-condition scores are stored per query, so every aggregation (and the holistic
baseline itself) is replayed from the same candidates: the comparison isolates the
verifier, not GPU noise between two runs. CIRR is a development set (DR-01), so its
labels may be used to choose the method.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_qwen_benchmark import load_gallery, write_json, write_line  # noqa: E402

from src.data.cirr_dataset import CIRRDataset  # noqa: E402
from src.data.schemas import QueryPrediction  # noqa: E402
from src.evaluation.condition_replay import compare, default_variants, has_conditions, replay  # noqa: E402
from src.models.shared_qwen import QwenEmbeddingBackbone  # noqa: E402
from src.pipeline.cir_pipeline import AutonomousCIRPipeline  # noqa: E402
from src.pipeline.stages import Stage1Record, fuse_record  # noqa: E402

TOP_K = 50
EXPECTED_PARAMETERS = 3_536_942_080
VAL_QUERY_COUNT = 4_181


def summarize(report: dict[str, Any]) -> str:
    lines = ["| Subset | Ranking | mAP@10 | R@1 | R@10 | Overall | ΔAP@10 vs holistic [95% CI] |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |"]
    for subset, block in report.items():
        for name, row in block["rankings"].items():
            m = row["metrics"]
            test = next((v for k, v in row.items() if k.startswith("vs_")), None)
            delta = (f"{test['mean_diff'] * 100:+.2f} [{test['ci95_low'] * 100:+.2f}, {test['ci95_high'] * 100:+.2f}]"
                     if test and test.get("queries") else "")
            lines.append(f"| {subset} ({block['queries']}) | {name} | {m['mAP@10'] * 100:.2f} | "
                         f"{m['Recall@1'] * 100:.2f} | {m['Recall@10'] * 100:.2f} | {m['Overall_Score'] * 100:.2f} | {delta} |")
    return "\n".join(lines)


def run_compare(root: Path, work: Path, config: dict[str, Any], provenance: dict[str, Any], *,
                query_batch_size: int = 32, query_limit: int | None = None) -> dict[str, Any]:
    import torch
    import transformers

    started_all = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("The CIRR comparison needs a GPU.")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU {gpu.name}, {gpu.total_memory / 2**30:.2f} GiB", flush=True)
    work.mkdir(parents=True, exist_ok=True)

    corpus, gallery_sha = load_gallery(root, "val")
    ds = CIRRDataset(root, split="val", for_training=False)
    paths = {item.image_id: item.image_path for item in corpus}
    queries = sorted(ds.queries, key=lambda q: q.query_id)
    if len(queries) != VAL_QUERY_COUNT or ds.qrels.keys() != {q.query_id for q in queries}:
        raise ValueError("CIRR val must have 4,181 queries with one target each.")
    queries = [replace(q, reference_paths=[paths[i] for i in q.reference_ids]) for q in queries]
    if query_limit is not None:
        queries = queries[:query_limit]

    started = time.perf_counter()
    pipeline = AutonomousCIRPipeline(config, allow_local_fallback=False)
    audit = pipeline.auditor.to_dict()
    if (
        not isinstance(pipeline.backbone, QwenEmbeddingBackbone) or pipeline.fallback_components
        or audit["total_parameters"] != EXPECTED_PARAMETERS or not audit["compliant"]
        or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"])
    ):
        raise RuntimeError("Shared Qwen failed the exact parameter audit.")
    print(pipeline.auditor.to_markdown_table(), flush=True)
    run: dict[str, Any] = {
        **provenance, "purpose": "CIRR val: holistic vs per-condition verifier", "config": config,
        "backbone_signature": pipeline.backbone_signature, "gpu": gpu.name, "torch": str(torch.__version__),
        "transformers": transformers.__version__, "compliance_audit": audit, "fallback_mode": False,
        "valid_for_submission": False, "model_load_seconds": round(time.perf_counter() - started, 3),
        "gallery_split_sha256": gallery_sha, "queries": len(queries), "query_limit": query_limit,
        "val_captions_sha256": hashlib.sha256((root / "captions/cap.rc2.val.json").read_bytes()).hexdigest(),
    }
    write_json(work / "run.json", run)

    torch.cuda.reset_peak_memory_stats()
    run["gallery_index"] = {**pipeline.build_gallery_index(corpus, save_dir=work / "gallery"),
                            "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    vectors = pipeline.backbone.encode_queries([(q.reference_paths, q.modification_text) for q in queries],
                                               query_batch_size)
    if vectors.shape != (len(queries), pipeline.backbone.embed_dim) or not np.isfinite(vectors).all():
        raise ValueError("Query embeddings are incomplete or non-finite.")
    records = [pipeline.run_stage1(q, top_k=TOP_K, query_embedding=v) for q, v in zip(queries, vectors, strict=True)]
    run["stage1_seconds"] = round(time.perf_counter() - started, 3)
    run["stage1_peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    torch.cuda.reset_peak_memory_stats()
    with (work / "stage1.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(record.to_json() + "\n")
    write_json(work / "run.json", run)

    details: dict[str, dict[str, Any]] = {}
    latencies: dict[str, list[float]] = {"holistic": [], "per_condition": []}
    with (work / "stage2.jsonl").open("w", encoding="utf-8", buffering=1, newline="\n") as output:
        for number, record in enumerate(records, 1):
            start = time.perf_counter()
            probs, _, route, detail = pipeline.rerank_record_detail(record)
            if detail is None or probs.keys() != set(record.candidate_ids[:TOP_K]):
                raise ValueError(f"Stage 2 must score all Stage 1 candidates for {record.query_id}.")
            fused = fuse_record(record, probs, config["fusion"], TOP_K)
            ms = (time.perf_counter() - start) * 1000
            latencies["per_condition" if has_conditions(detail) else "holistic"].append(ms)
            details[record.query_id] = detail
            write_line(output, {"query_id": record.query_id, "route": route,
                                "image_ids": [c.image_id for c in fused], "rerank_fusion_ms": round(ms, 3),
                                "verifier_detail": detail})
            if number == 1 or number % 100 == 0 or number == len(records):
                print(f"Stage 2 {number:,}/{len(records):,} · {ms / 1000:.3f} s/query · {route}", flush=True)

    def stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"queries": 0}
        ordered = sorted(values)
        return {"queries": len(values), "mean_ms": round(sum(values) / len(values), 3),
                "p50_ms": round(ordered[len(values) // 2], 3), "p95_ms": round(ordered[int(0.95 * (len(values) - 1))], 3)}

    run["stage2_latency"] = {route: stats(v) for route, v in latencies.items()}
    run["stage2_latency"]["all"] = stats([x for v in latencies.values() for x in v])
    run["stage2_peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    by_id = {r.query_id: r for r in records}
    rankings = replay(by_id, details, config["fusion"], TOP_K, default_variants())
    rankings["stage1"] = [QueryPrediction(r.query_id, r.candidate_ids[:TOP_K]) for r in records]
    split_ids = {qid for qid, d in details.items() if has_conditions(d)}
    report = compare(rankings, ds.qrels, {"all": set(details), "split": split_ids,
                                          "not_split": set(details) - split_ids})
    write_json(work / "metrics.json", report)
    run["split_queries"] = len(split_ids)
    run["wall_seconds"] = round(time.perf_counter() - started_all, 3)
    write_json(work / "run.json", run)
    table = summarize(report)
    (work / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    print({"split_queries": len(split_ids), **run["stage2_latency"]}, flush=True)
    return run
