"""Run the shared-Qwen pipeline over PinPoint on Kaggle.

Called from the RTX notebook written by kaggle/build_pinpoint_shared_qwen.py:

1. index the PinPoint gallery (or reuse an index from an earlier run's output),
2. encode every query and keep the Stage 1 pool (`stage1_pool_size`, at least 50),
3. verify and fuse the whole pool, appending one line with the final 50 per query to stage2.jsonl.

A later run can mount an earlier output and continue: the gallery index is
reused when it matches, and Stage 2 skips queries already written for the same
Stage 1 file and verifier. Scoring is optional and follows ranking export.
With `part=(i, n)` the run covers every n-th query; kaggle/merge_pinpoint_parts.py joins the parts.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.schemas import CorpusItem, QueryPrediction
from src.models.shared_qwen import QwenEmbeddingBackbone
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import Stage1Record, fuse_record
from src.submission.codabench_exporter import (
    export_codabench_submission, phase_predictions, phase_query_id, validate_predictions,
)
from src.submission.config_trace import has_config_trace

TOP_K = 50
EXPECTED_PARAMETERS = 3_536_942_080
PINPOINT_QUERIES = 7_635
PINPOINT_CORPUS = 109_600
RUN_FILE = "run.json"
# Ranking code hashed into run.json; scripts/score_pinpoint.py compares it with the
# local checkout so a score is always tied to the code that produced the ranking.
RANKING_CODE = ("src/pipeline", "src/models", "src/indexing", "src/data/query_normalizer.py",
                "src/data/handoff.py", "src/data/pinpoint_dataset.py", "kaggle/pinpoint_shared_qwen.py")
# Throughput-only settings the notebook may change. Everything else must equal the YAML.
RUNTIME_KEYS = {("retriever", "image_loader_workers"), ("reranker", "batch_size"),
                ("reranker", "prefetch_batches")}


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(code_root: Path) -> dict[str, str]:
    """sha256 of every ranking-code file, with LF line endings (same on Windows and Linux)."""
    hashes = {}
    for entry in RANKING_CODE:
        path = code_root / entry
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        for file in files:
            hashes[file.relative_to(code_root).as_posix()] = hashlib.sha256(
                file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return hashes


def strip_runtime_keys(config: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(config))
    for section, key in RUNTIME_KEYS:
        out.get(section, {}).pop(key, None)
    # The SHA-256 next to the path pins the adapter, so its folder may differ on Kaggle.
    (out.get("reranker", {}).get("adapter") or {}).pop("path", None)
    return out


def official_key(query_id: str) -> str:
    """PinPoint evaluate.py keys results by the 5-digit number: query_00001 -> 00001."""
    return query_id.removeprefix("query_")


def write_line(stream: Any, row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def load_corpus(ds: PinPointEvalDataset) -> tuple[list[CorpusItem], list[str]]:
    """Gallery items whose image exists, and the IDs that could not be mirrored."""
    present, missing = [], []
    for item in ds.corpus:
        if Path(item.image_path).is_file():
            present.append(item)
        else:
            missing.append(item.image_id)
    return present, sorted(missing)


INDEX_KEYS = ("config_without_runtime_keys", "code_sha256", "backbone_signature",
              "source_sha256", "checkpoint_manifest_sha256")


def compatible_source(earlier: dict[str, Any], run: dict[str, Any]) -> bool:
    """Only reuse artifacts with matching code, weights and traceable origin."""
    if earlier.get("fallback_mode") is not False:
        return False
    if earlier.get("complete") and earlier.get("valid_for_submission") is not True:
        return False
    return all(bool(run.get(key)) and earlier.get(key) == run[key] for key in INDEX_KEYS)


def find_reusable_index(search_root: Path | None, signature: str, corpus: list[CorpusItem],
                        run: dict[str, Any]) -> Path | None:
    """An index folder from a mounted earlier run with the same backbone, image IDs, config and code."""
    if search_root is None or not search_root.exists():
        return None
    wanted = {item.image_id for item in corpus}
    for meta_path in sorted(search_root.rglob("index_metadata.json")):
        run_path = meta_path.parent.parent / RUN_FILE
        if not run_path.is_file():
            continue
        earlier = json.loads(run_path.read_text(encoding="utf-8"))
        if not compatible_source(earlier, run):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stats = meta.get("indexing_stats", meta)
        if stats.get("backbone_model") != signature:
            continue
        if set(meta.get("image_ids", [])) == wanted:
            return meta_path.parent
    return None


def localize_index(index_dir: Path, corpus: list[CorpusItem], dest: Path) -> Path:
    """Copy a mounted index and point its image paths at this run's extracted gallery."""
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    for file in index_dir.iterdir():
        if file.is_file() and file.name != "index_metadata.json":
            shutil.copy2(file, dest / file.name)
    meta = json.loads((index_dir / "index_metadata.json").read_text(encoding="utf-8"))
    paths = {item.image_id: item.image_path for item in corpus}
    meta["image_paths"] = {image_id: paths[image_id] for image_id in meta["image_ids"]}
    (dest / "index_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


SAME_METHOD_KEYS = ("parquet_sha256", "index_signatures_sha256", "query_limit", "gallery_missing", "part")


def find_resume_stage1(resume: Path | None, run: dict[str, Any]) -> Path | None:
    """Folder of an earlier run with the same method, data and gallery, holding stage1.jsonl."""
    if resume is None or not resume.exists():
        return None
    for path in sorted(resume.rglob(RUN_FILE)):
        folder = path.parent
        if not (folder / "stage1.jsonl").is_file():
            continue
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if not compatible_source(earlier, run):
            continue
        stage2 = folder / "stage2.jsonl"
        if stage2.is_file() and (earlier.get("stage2") or {}).get("stage2_sha256") != sha256_file(stage2):
            continue
        stage1 = earlier.get("stage1") or {}
        if (all(earlier.get(key) == run.get(key) for key in SAME_METHOD_KEYS)
                and stage1.get("stage1_sha256") == sha256_file(folder / "stage1.jsonl")):
            return folder
    return None


def read_done(resume: Path | None, stage1_sha: str) -> dict[str, dict[str, Any]]:
    """Stage 2 lines of an earlier run made from the same stage1.jsonl."""
    if resume is None or not resume.exists():
        return {}
    done: dict[str, dict[str, Any]] = {}
    path = resume / "stage2.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # a line cut by a timeout ends the usable part
                if row.get("stage1_sha256") == stage1_sha:
                    done[row["query_id"]] = row
    return done


def pool_depth(config: dict[str, Any]) -> int:
    """Number of Stage 1 candidates that Stage 2 scores for every query."""
    return max(TOP_K, int(config["reranker"].get("adaptive_gate", {}).get("stage1_pool_size", TOP_K)))


def select_part(queries: list[Any], part: tuple[int, int] | None) -> list[Any]:
    """Every n-th query, so neighbours that share a reference are spread over the parts."""
    if part is None:
        return queries
    index, count = part
    if not 1 <= index <= count:
        raise ValueError(f"Part {index}/{count} does not exist")
    return queries[index - 1::count]


def run_pinpoint(root: Path, work: Path, config: dict[str, Any], provenance: dict[str, Any], *,
                 code_root: Path, query_batch_size: int = 32, query_limit: int | None = None,
                 resume_root: Path | None = None, stage2_budget_seconds: float | None = None,
                 part: tuple[int, int] | None = None) -> dict[str, Any]:
    import torch
    import transformers

    started_all = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("PinPoint inference needs a GPU.")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU {gpu.name}, {gpu.total_memory / 2**30:.2f} GiB", flush=True)
    if (work / "export").exists():
        raise FileExistsError("Choose a fresh output folder to avoid reusing a previous export.")
    work.mkdir(parents=True, exist_ok=True)

    ds = PinPointEvalDataset(root, for_training=False)
    corpus, missing_images = load_corpus(ds)
    if len(ds.corpus) != PINPOINT_CORPUS or len(ds.queries) != PINPOINT_QUERIES:
        raise ValueError(f"Expected {PINPOINT_CORPUS:,} images and {PINPOINT_QUERIES:,} queries, "
                         f"found {len(ds.corpus):,} and {len(ds.queries):,}.")
    queries = sorted(ds.queries, key=lambda query: query.query_id)
    lost_refs = sorted({r for q in queries for r, p in zip(q.reference_ids, q.reference_paths) if not Path(p).is_file()})
    if lost_refs:
        raise FileNotFoundError(f"{len(lost_refs)} reference images are missing, e.g. {lost_refs[:3]}")
    complete = query_limit is None and part is None
    queries = select_part(queries, part)
    if query_limit is not None:
        queries = queries[:query_limit]
    multi = sum(1 for q in queries if len(q.reference_ids) > 1)
    print(f"PinPoint {len(corpus):,} gallery images ({len(missing_images)} not mirrored), "
          f"{len(queries):,} queries ({multi:,} multi-image)", flush=True)

    started = time.perf_counter()
    pipeline = AutonomousCIRPipeline(config, allow_local_fallback=False)
    audit = pipeline.auditor.to_dict()
    expected = EXPECTED_PARAMETERS + int((config["reranker"].get("adapter") or {}).get("parameters", 0))
    if (
        not isinstance(pipeline.backbone, QwenEmbeddingBackbone) or pipeline.fallback_components
        or audit["total_parameters"] != expected or not audit["compliant"]
        or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"])
    ):
        raise RuntimeError("Shared Qwen failed the exact parameter audit.")
    print(pipeline.auditor.to_markdown_table(), flush=True)
    model_load_sec = time.perf_counter() - started

    run: dict[str, Any] = {
        **provenance, "purpose": "PinPoint inference",
        "labels_scored": False, "fallback_mode": False, "valid_for_submission": False,
        "complete": False, "config": config, "config_without_runtime_keys": strip_runtime_keys(config),
        "code_sha256": code_hashes(code_root), "backbone_signature": pipeline.backbone_signature,
        "gpu": gpu.name, "torch": str(torch.__version__), "transformers": transformers.__version__,
        "compliance_audit": audit, "model_load_seconds": round(model_load_sec, 3),
        "gallery_images": len(corpus), "gallery_missing": missing_images,
        "queries": len(queries), "query_limit": query_limit, "part": None if part is None else list(part), "multi_image_queries": multi,
        "parquet_sha256": sha256_file(root / "pinpoint_licensed.parquet"),
        "index_signatures_sha256": sha256_file(root / "index_signatures.txt"),
    }
    write_json(work / RUN_FILE, run)

    # 1. Gallery: reuse an index from a mounted earlier run, else encode (offline cost, RR-06).
    index_dir = work / "gallery"
    reusable = find_reusable_index(resume_root, pipeline.backbone_signature, corpus, run)
    torch.cuda.reset_peak_memory_stats()
    if reusable is not None:
        print(f"Reusing gallery index {reusable}", flush=True)
        stats = pipeline.load_gallery_index(localize_index(reusable, corpus, index_dir), corpus=corpus)
        stats = {**stats, "reused_from": str(reusable)}
    else:
        print(f"Encoding the PinPoint gallery ({len(corpus):,} images)", flush=True)
        stats = pipeline.build_gallery_index(corpus, save_dir=index_dir)
    run["gallery_index"] = {**stats, "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    write_json(work / RUN_FILE, run)
    print({k: v for k, v in run["gallery_index"].items() if not isinstance(v, (list, dict))}, flush=True)

    # 2. Queries and Stage 1. A resumed run reuses the earlier stage1.jsonl so that
    # Stage 2 lines stay tied to the same candidates (GPU encoding is not bit-exact).
    previous = find_resume_stage1(resume_root, run)
    if previous is not None:
        print(f"Reusing Stage 1 from {previous}", flush=True)
        (work / "stage1.jsonl").write_bytes((previous / "stage1.jsonl").read_bytes())
        earlier = json.loads((previous / RUN_FILE).read_text(encoding="utf-8"))
        for name in ("query_encoding", "stage1"):
            run[name] = {**earlier[name], "reused_from": str(previous)}
        with (work / "stage1.jsonl").open(encoding="utf-8") as fh:
            records = [Stage1Record.from_json(line) for line in fh if line.strip()]
        local = {q.query_id: q.reference_paths for q in queries}
        records = [replace(r, reference_paths=local[r.query_id],
                           candidate_paths=[pipeline.index.image_paths[c] for c in r.candidate_ids])
                   for r in records]
        if [r.query_id for r in records] != [q.query_id for q in queries]:
            raise ValueError("The resumed stage1.jsonl does not cover the same queries.")
    else:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        vectors = pipeline.backbone.encode_queries([(q.reference_paths, q.modification_text) for q in queries],
                                                   query_batch_size)
        encode_sec = time.perf_counter() - started
        if vectors.shape != (len(queries), pipeline.backbone.embed_dim) or not np.isfinite(vectors).all():
            raise ValueError("PinPoint query embeddings are incomplete or non-finite.")
        np.save(work / "query_embeddings.npy", vectors, allow_pickle=False)
        started = time.perf_counter()
        records = [pipeline.run_stage1(query, top_k=TOP_K, query_embedding=vector)
                   for query, vector in zip(queries, vectors, strict=True)]
        search_sec = time.perf_counter() - started
        with (work / "stage1.jsonl").open("w", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(record.to_json() + "\n")
        run["query_encoding"] = {"seconds": round(encode_sec, 3), "qps": round(len(queries) / encode_sec, 3),
                                 "batch_size": query_batch_size,
                                 "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        run["stage1"] = {"search_seconds": round(search_sec, 3)}
    depth = pool_depth(config)
    if any(len(record.candidate_ids) != depth for record in records):
        raise ValueError(f"Stage 1 must return {depth} candidates for every query.")
    stage1_sha = sha256_file(work / "stage1.jsonl")
    run["stage1"]["stage1_sha256"] = stage1_sha
    write_json(work / RUN_FILE, run)

    # 3. Stage 2 (verifier + fusion), resumable.
    # A matching shortlist alone does not prove that the same verifier produced a row.
    done = read_done(previous, stage1_sha)
    print(f"Stage 2: {len(done):,} queries reused from an earlier run", flush=True)
    pipeline.profiler.start_session()
    stopped_early = False
    started = time.perf_counter()
    routes: dict[str, int] = {}
    with (work / "stage2.jsonl").open("w", encoding="utf-8", buffering=1, newline="\n") as output:
        for number, record in enumerate(records, 1):
            if record.query_id in done:
                row = done[record.query_id]
            else:
                if stage2_budget_seconds is not None and time.perf_counter() - started > stage2_budget_seconds:
                    stopped_early = True
                    break
                row = score_one(pipeline, record, config, stage1_sha)
            routes[str(row.get("route"))] = routes.get(str(row.get("route")), 0) + 1
            write_line(output, row)
            if number == 1 or number % 100 == 0 or number == len(records):
                print(f"Stage 2 {number:,}/{len(records):,} · {row['rerank_fusion_ms'] / 1000:.3f} s/query", flush=True)
    performance = pipeline.profiler.end_session()
    written = sum(1 for _ in (work / "stage2.jsonl").open(encoding="utf-8"))
    run["stage2"] = {"queries_written": written, "reused_from_resume": len(done), "stopped_early": stopped_early,
                     "routes": routes, "performance_new_queries": performance,
                     "stage2_sha256": sha256_file(work / "stage2.jsonl")}
    run["complete"] = complete and written == len(records)
    run["part_complete"] = query_limit is None and written == len(records)

    if written == len(records):
        with (work / "stage2.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        finalize_rankings(work, run, rows, [q.query_id for q in queries], {item.image_id for item in corpus})
    run["wall_seconds"] = round(time.perf_counter() - started_all, 3)
    write_json(work / RUN_FILE, run)
    print(f"Run complete={run['complete']} · {written:,}/{len(records):,} queries · "
          f"{run['wall_seconds'] / 60:.1f} min", flush=True)
    return run


def score_one(pipeline: AutonomousCIRPipeline, record: Stage1Record, config: dict[str, Any],
              stage1_sha: str) -> dict[str, Any]:
    start = time.perf_counter()
    probabilities, count, route, detail = pipeline.rerank_record_detail(record)
    row = make_row(record, config, stage1_sha, probabilities, route, detail)
    row["rerank_fusion_ms"] = round((time.perf_counter() - start) * 1000, 3)
    pipeline.profiler.record_query(row["rerank_fusion_ms"], count)
    return row


def make_row(record: Stage1Record, config: dict[str, Any], stage1_sha: str,
             probabilities: dict[str, float], route: str | None, detail: dict[str, Any] | None) -> dict[str, Any]:
    if len(probabilities) != pool_depth(config) or probabilities.keys() != set(record.candidate_ids):
        raise ValueError(f"Stage 2 must score all Stage 1 candidates for {record.query_id}.")
    fused = fuse_record(record, probabilities, config["fusion"], TOP_K)
    return {
        "query_id": record.query_id, "stage1_sha256": stage1_sha,
        "image_ids": [candidate.image_id for candidate in fused],
        "stage1_ids": record.candidate_ids[:TOP_K],
        "verifier_ids": sorted(record.candidate_ids, key=probabilities.__getitem__, reverse=True)[:TOP_K],
        "p_yes": {cid: round(float(p), 6) for cid, p in probabilities.items()},
        "candidates": [asdict(candidate) for candidate in fused], "route": route,
        "fallback": False,
        # Raw holistic and per-condition scores: lets scripts/score_pinpoint.py replay the
        # other aggregations without another GPU run.
        "verifier_detail": detail,
    }


def finalize_rankings(work: Path, run: dict[str, Any], rows: list[dict[str, Any]],
                      query_ids: list[str], gallery_ids: set[str]) -> None:
    """Validate freshly generated rankings before any optional label scoring."""
    predictions = predictions_from_rows(rows)
    validate_predictions(predictions, query_ids, min_k=TOP_K, max_k=TOP_K)
    stage1_sha = run["stage1"]["stage1_sha256"] if "stage1" in run else run["stage1_sha256"]
    for row in rows:
        if (row.get("fallback") is not False or row["stage1_sha256"] != stage1_sha
                or not row["p_yes"].keys() >= {*row["image_ids"], *row["stage1_ids"]}
                or not gallery_ids.issuperset(row["image_ids"])):
            raise ValueError(f"Invalid Stage 2 ranking for {row['query_id']}")
    export_rankings(work, rows)
    audit = run["compliance_audit"]
    exact = (audit["compliant"] is True and 0 < audit["total_parameters"] <= 4_000_000_000
             and bool(audit["components"]) and all(c["counted_mode"] == "exact_pytorch" for c in audit["components"]))
    eligible = (exact and run["complete"] and run.get("query_limit") is None and len(query_ids) == PINPOINT_QUERIES
                and run["fallback_mode"] is False and has_config_trace(run))
    run["valid_for_submission"] = eligible
    run["model_mode"] = {"valid_for_submission": eligible, "fallback_mode": run["fallback_mode"]}
    if eligible:
        # Q6 defines the IDs. Preflight still needs the independent phase files.
        output = work / "export"
        export_codabench_submission(phase_predictions(predictions, "pinpoint"), output,
                                    expected_query_ids=[phase_query_id(q, "pinpoint") for q in query_ids])
        write_json(output / "pipeline_diagnostics.json", {
            "model_mode": run["model_mode"], "compliance_audit": run["compliance_audit"],
            "run_config": {k: run[k] for k in (
                "config_path", "config_sha256", "config_yaml", "config", "checkpoint_manifest_sha256",
                "identity", "a9_sha256", "v7_adapter_sha256", "v7_state_sha256", "v7_step",
                "source_sha256", "git_commit", "git_dirty",
            ) if k in run},
            "phase_ids_verified": False,
        })


def export_rankings(work: Path, rows: list[dict[str, Any]]) -> None:
    """Fused predictions in the repo format and in PinPoint's evaluate.py format.

    Only the fused ranking is exported: the Stage 1 and verifier-only ablations stay
    inside stage2.jsonl and are scored by scripts/score_pinpoint.py --ablations."""
    with (work / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            write_line(output, {"query_id": row["query_id"], "image_ids": row["image_ids"]})
    write_json(work / "pinpoint_results_fused.json", official_results(rows, "image_ids"))


def official_results(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return {official_key(row["query_id"]): {"retrieved_items": row[key]} for row in rows}


def predictions_from_rows(rows: list[dict[str, Any]], key: str = "image_ids") -> list[QueryPrediction]:
    return [QueryPrediction(row["query_id"], list(row[key])) for row in rows]

