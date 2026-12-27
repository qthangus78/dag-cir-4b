"""Mine external CIR candidates with pinned S1 and Qwen8B for offline review."""
from __future__ import annotations

import gc
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from cir_labels_core import digest, file_hash, read_json, write_json, write_rows
import cir_s1_mining as s1
from external_cir import FLAGS, INPUT, OUT, load_inputs


def combine_references(queries: list[dict], vectors: np.ndarray) -> np.ndarray:
    counts = [len(q["reference_ids"]) for q in queries]
    if not counts or min(counts) < 1 or sum(counts) != len(vectors):
        raise ValueError("Incomplete S1 reference embeddings")
    summed = np.add.reduceat(vectors, np.cumsum([0] + counts[:-1]), axis=0)
    norms = np.linalg.norm(summed, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid multi-reference vector")
    return summed / norms


def retrieve(config: dict, data: dict, paths: dict, report: dict) -> list[list[dict]]:
    import faiss
    import torch
    from src.indexing.faiss_index import OfflineVectorIndex

    frozen, = INPUT.rglob("cirr_s1/gallery_index")
    meta = read_json(frozen.parent / "manifest.json")
    if (meta["cirr_train_id"] != config["cirr_train_id"] or meta["s1_revision"] != s1.S1_REVISION
            or any(file_hash(frozen / k) != v for k, v in config["frozen"].items())):
        raise ValueError("CIRR S1 cache does not match the pinned index")
    base = read_json(frozen / "index_metadata.json")["image_ids"]
    if set(base) != set(data["pools"]["train"]) - data["images"].keys():
        raise ValueError("Unexpected S1 gallery IDs")
    cached = faiss.read_index(str(frozen / "gallery.faiss"))
    vectors = dict(zip(base, cached.reconstruct_n(0, len(base)), strict=True))
    start = time.perf_counter()
    model, processor = s1.load_s1(s1.model_snapshot(s1.S1_MODEL, s1.S1_REVISION))
    report["s1_audit"] = s1.audit_model("offline_mining_s1", s1.S1_MODEL, "MIT", 7_570_000_000, model)
    report["s1_load_sec"] = time.perf_counter() - start
    batch = config["batch_size"]
    start = time.perf_counter()
    extra = sorted(set().union(*data["pools"].values()) - set(base))
    new = s1.s1_encode(model, processor, [paths[i] for i in extra], batch, "external gallery",
                       settings=config.get("throughput"), report=report)
    vectors.update(zip(extra, new, strict=True))
    indexes = {}
    for name, ids in data["pools"].items():
        idx = OfflineVectorIndex()
        idx.build(ids, [data["relative"][i] for i in ids], np.stack([vectors[i] for i in ids]))
        if idx.backend_used != "faiss_FlatIP":
            raise RuntimeError("S1 needs FAISS FlatIP")
        indexes[name] = idx
    report["indexing_sec"] = time.perf_counter() - start
    report["gallery_counts"] = {k: len(v) for k, v in data["pools"].items()}
    start = time.perf_counter()
    queries = data["queries"]
    # MERIT uses literal <image> placeholders. LLaVA inserts its own token for each actual image.
    pairs = [(paths[i], q["modification_text"].replace("<image>", ""))
             for q in queries for i in q["reference_ids"]]
    raw = s1.s1_encode(model, processor, [p for p, _ in pairs], batch, "S1 references", [t for _, t in pairs],
                       config.get("throughput"), report)
    encoded = combine_references(queries, raw)
    report["query_encoding_sec"] = time.perf_counter() - start
    start = time.perf_counter()
    pools = []
    for q, vector in zip(queries, encoded, strict=True):
        ids, scores = indexes[q["pool"]].search(vector, top_k=s1.DEPTH, exclude_ids=set(q["reference_ids"]))
        if len(ids) != s1.DEPTH or not np.isfinite(scores).all():
            raise ValueError(f"Invalid S1 results for {q['query_id']}")
        pools.append([dict(image_id=i, image_path=data["relative"][i], s1_rank=rank, s1_score=float(score))
                      for rank, (i, score) in enumerate(zip(ids, scores, strict=True), 1)])
    report["search_sec"] = time.perf_counter() - start
    report["s1_peak_bytes"] = torch.cuda.max_memory_allocated()
    return pools


def review_rows(q: dict, pool: list[dict], scores: list[float], relative: dict) -> tuple[dict, list, list]:
    if set(q["reference_ids"]) & {item["image_id"] for item in pool}:
        raise ValueError("Reference in S1 pool")
    ranked, chosen = s1.score_pool(pool, scores)
    for item in ranked + chosen:
        item["is_official_anchor"] = item["image_id"] in q["positive_ids"]
    refs = [relative[i] for i in q["reference_ids"]]
    query = {**q, **FLAGS, "reference_paths": refs}
    selected = [{**query, **item} for item in chosen]
    # Keep controls separate from the 6+2 selection and labels out of the judge prompts.
    ids = list(dict.fromkeys([item["image_id"] for item in chosen] + q["positive_ids"]))
    judge = [dict(**FLAGS, pair_id=digest([q["query_id"], i]), base_query_id=q["query_id"],
                  split=q["split"], reference_ids=q["reference_ids"], reference_paths=refs,
                  modification=q["modification_text"], candidate_id=i, candidate_path=relative[i]) for i in ids]
    return {**query, "candidates": ranked}, selected, judge


def run(config: dict) -> None:
    import torch
    from src.models.reranker import CrossModalReranker

    data, paths, _ = load_inputs(config)
    report = {**FLAGS, "config": config, "gpu": torch.cuda.get_device_name(), "s1_revision": s1.S1_REVISION,
              "reranker_revision": s1.RERANKER_REVISION, "multi_reference": "normalized sum of S1 joint vectors"}
    pools = retrieve(config, data, paths, report)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = CrossModalReranker(str(s1.model_snapshot(s1.RERANKER_MODEL, s1.RERANKER_REVISION)),
                               dtype=s1.PRECISION, batch_size=config["rerank_batch"], allow_fallback=False)
    report["reranker_audit"] = s1.audit_model("offline_mining_reranker", s1.RERANKER_MODEL, model.license_name,
                                               s1.RERANKER_DECLARED_PARAMS, model.torch_module)
    report["reranker_load_sec"] = time.perf_counter() - start
    start = time.perf_counter()
    complete, selected, judge = [], [], []
    jobs = [([paths[i] for i in q["reference_ids"]], q["modification_text"], [paths[c["image_id"]] for c in pool])
            for q, pool in zip(data["queries"], pools, strict=True)]
    results = s1.score_jobs(model, jobs, config, report.setdefault("batch_stats", {}))
    for n, (q, pool, scores) in enumerate(zip(data["queries"], pools, results, strict=True), 1):
        top, short, pairs = review_rows(q, pool, scores, data["relative"])
        complete.append(top)
        selected.extend(short)
        judge.extend(pairs)
        if n == 1 or n % 25 == 0:
            print(f"Reranked {n}/{len(pools)} after {time.perf_counter() - start:.1f}s", flush=True)
    report.update(query_count=len(pools), reranked_count=len(pools) * s1.DEPTH, selected_count=len(selected),
                  judge_count=len(judge), rerank_sec=time.perf_counter() - start,
                  reranker_peak_bytes=torch.cuda.max_memory_allocated())
    temp = OUT / "external_review"
    temp.mkdir(exist_ok=True)
    files = {"reranked_top20.jsonl": complete, "candidates.jsonl": selected, "judge_pairs.jsonl": judge}
    for name, rows in files.items():
        write_rows(temp / name, rows)
    report["files"] = {name: file_hash(temp / name) for name in files}
    write_json(temp / "manifest.json", report)
    with ZipFile(OUT / "external-s1-review.zip", "w", ZIP_DEFLATED) as archive:
        for name in [*files, "manifest.json"]:
            archive.write(temp / name, name)
    print(report, flush=True)
