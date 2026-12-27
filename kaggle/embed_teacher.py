"""Score the new MERIT and FashionIQ train queries with the offline 8B teacher on Kaggle.

MERIT queries bring their own labelled images. FashionIQ has no hard negatives, so BGE-VL-MLLM-S1 first
finds the 20 closest gallery photos for each query. The run resumes from an earlier output of the same pack.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import time
from typing import Any
from zipfile import ZipFile

import cir_s1_mining as s1
from cir_labels_core import file_hash
from src.data.schemas import DatasetSplitGuard

SCORES, POOLS, STATUS = "teacher_scores.jsonl", "s1_pools.json", "teacher_status.json"
MEMBER = re.compile(r"images/(?:merit_\d+|fashioniq_[A-Z0-9]{10})\.(?:jpg|png|webp)")


def check_manifest(data: dict[str, Any], members: list[str], query_count: int) -> None:
    """Refuse a pack that is incomplete, repeated or not made of train queries."""
    queries, files = data["queries"], data["files"]
    if len(set(members)) != len(members) or any(m != "manifest.json" and not MEMBER.fullmatch(m) for m in members):
        raise ValueError("Unexpected archive members")
    if len(queries) != query_count or len({q["query_id"] for q in queries}) != query_count:
        raise ValueError("Unexpected query roster")
    needed = set(data["gallery_ids"]) | {i for q in queries for k in ("reference_ids", "positive_ids", "hard_negative_ids")
                                         for i in q[k]}
    if needed - files.keys() or set(files.values()) - set(members):
        raise ValueError("The pack does not hold every photo")
    for q in queries:
        if q["split"] != "train" or q["source"] not in ("MERIT", "FashionIQ") or not q["modification_text"]:
            raise ValueError(f"Unexpected query: {q['query_id']}")
        if q["source"] == "FashionIQ" and not set(q["positive_ids"]) <= set(data["gallery_ids"]):
            raise ValueError(f"Target outside the gallery: {q['query_id']}")


def candidates_for(query: dict[str, Any], pools: dict[str, list[str]]) -> list[str]:
    """Always score the target, then the released negatives or the mined shortlist."""
    others = query["hard_negative_ids"] if query["source"] == "MERIT" else pools[query["query_id"]]
    return list(dict.fromkeys([*query["positive_ids"], *others]))


def read_scores(path: Path) -> dict[str, dict]:
    """Read finished rows. A run that stopped mid-write leaves one broken last line."""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        rows[row["query_id"]] = row
    return rows


def previous_run(archive_sha256: str) -> tuple[dict[str, dict], dict[str, list[str]], int]:
    found = []
    for path in Path("/kaggle/input").rglob(STATUS):
        status = json.loads(path.read_bytes())
        if status.get("archive_sha256") == archive_sha256 and not status["fallback_mode"]:
            found.append((status["scored"], str(path), status["s1_parameters"]))
    if not found:
        return {}, {}, 0
    _, name, parameters = max(found)
    folder = Path(name).parent
    return read_scores(folder / SCORES), json.loads((folder / POOLS).read_bytes()), parameters


def mine_fashion(queries: list[dict], gallery: list[str], paths: dict[str, str], batch: int,
                 settings: dict | None = None) -> tuple[dict[str, list[str]], int]:
    import numpy as np
    import torch
    from src.indexing.faiss_index import OfflineVectorIndex

    model, processor = s1.load_s1(s1.model_snapshot(s1.S1_MODEL, s1.S1_REVISION))
    parameters = s1.audit_model("offline_mining_s1", s1.S1_MODEL, "MIT", 7_570_000_000, model)["total_parameters"]
    files = [paths[i] for i in gallery]
    index = OfflineVectorIndex()
    index.build(gallery, files, s1.s1_encode(model, processor, files, batch, "FashionIQ gallery", settings=settings))
    if index.backend_used != "faiss_FlatIP":
        raise RuntimeError("S1 requires FAISS FlatIP")
    vectors = s1.s1_encode(model, processor, [paths[q["reference_ids"][0]] for q in queries], batch,
                           "FashionIQ queries", [q["modification_text"] for q in queries], settings)
    pools = {}
    for query, vector in zip(queries, vectors, strict=True):
        ids, scores = index.search(vector, top_k=s1.DEPTH, exclude_ids=set(query["reference_ids"]))
        if len(ids) != s1.DEPTH or not np.isfinite(scores).all():
            raise ValueError(f"Invalid shortlist: {query['query_id']}")
        pools[query["query_id"]] = list(ids)
    del model, processor, index
    gc.collect()
    torch.cuda.empty_cache()
    return pools, parameters


def run(config: dict[str, Any]) -> None:
    import torch
    from src.models.reranker import CrossModalReranker

    started = time.monotonic()
    s1.require_rtx_pro_6000()
    torch.set_num_threads(4)
    pack, = [p for p in Path("/kaggle/input").rglob(config["archive"]) if file_hash(p) == config["archive_sha256"]]
    DatasetSplitGuard.assert_trainable("Embed teacher input", pack)
    work = Path("/kaggle/temp/embed_teacher")
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(pack) as archive:
        data = json.loads(archive.read("manifest.json"))
        check_manifest(data, archive.namelist(), config["query_count"])
        archive.extractall(work)
    DatasetSplitGuard.assert_no_eval_overlap("Embed teacher input", data["files"])
    paths = {i: str(work / name) for i, name in data["files"].items()}
    queries = data["queries"]
    done, pools, s1_parameters = previous_run(config["archive_sha256"])
    print(f"{len(queries)} queries, {len(done)} already scored", flush=True)

    fashion = [q for q in queries if q["source"] == "FashionIQ"]
    if not {q["query_id"] for q in fashion} <= pools.keys():
        pools, s1_parameters = mine_fashion(fashion, data["gallery_ids"], paths, config["batch_size"],
                                           config.get("throughput"))

    output = Path("/kaggle/working/embed_teacher")
    output.mkdir(parents=True, exist_ok=True)
    (output / POOLS).write_text(json.dumps(pools), encoding="utf-8")
    reranker = CrossModalReranker(str(s1.model_snapshot(s1.RERANKER_MODEL, s1.RERANKER_REVISION)), dtype=s1.PRECISION,
                                  batch_size=config["rerank_batch"], allow_fallback=False)
    audit = s1.audit_model("offline_mining_reranker", s1.RERANKER_MODEL, reranker.license_name,
                           s1.RERANKER_DECLARED_PARAMS, reranker.torch_module)
    if reranker.using_fallback:
        raise RuntimeError("Expected the real 8B teacher")

    stats = {}

    def save_status() -> None:
        (output / STATUS).write_text(json.dumps({
            "archive_sha256": config["archive_sha256"], "query_count": len(queries), "scored": len(done),
            "batch_stats": stats, "throughput": config.get("throughput"),
            "complete": len(done) == len(queries), "s1_model": s1.S1_MODEL, "s1_revision": s1.S1_REVISION,
            "s1_parameters": s1_parameters, "reranker_model": s1.RERANKER_MODEL, "reranker_revision": s1.RERANKER_REVISION,
            "reranker_parameters": audit["total_parameters"], "fallback_mode": reranker.using_fallback, "teacher_only": True,
            "valid_for_submission": False, "seconds": round(time.monotonic() - started, 1)}, indent=1), encoding="utf-8")

    with (output / SCORES).open("w", encoding="utf-8", buffering=1) as stream:
        for row in done.values():
            stream.write(json.dumps(row) + "\n")
        save_status()
        left = [(q, candidates_for(q, pools)) for q in queries if q["query_id"] not in done]
        jobs = [([paths[i] for i in q["reference_ids"]], q["modification_text"], [paths[i] for i in ids])
                for q, ids in left]
        results = s1.score_jobs(reranker, jobs, config, stats)
        for query, ids in left:
            if time.monotonic() - started > config["time_limit_seconds"]:
                results.close()
                print("Time limit reached. Attach this output to a new run to continue.", flush=True)
                break
            scores = next(results)
            if len(scores) != len(ids) or not all(0 <= v <= 1 for v in scores):
                raise ValueError(f"Invalid scores: {query['query_id']}")
            row = {"query_id": query["query_id"], "modification_text": query["modification_text"],
                   "candidate_ids": ids, "scores": scores}
            stream.write(json.dumps(row) + "\n")
            done[query["query_id"]] = row
            if len(done) % 100 == 0 or len(done) == len(queries):
                save_status()
                print(f"8B scored {len(done)}/{len(queries)} at {time.monotonic() - started:.0f}s", flush=True)
    save_status()
