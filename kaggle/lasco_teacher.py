"""Offline LaSCo train teachers. Preserve WeMM order for both vector matrices and selection ties."""

from __future__ import annotations

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

import cir_s1_mining as s1
from cir_labels_core import write_json, write_rows
from lora_data import Guard, Row, read, sha
from wemm_lasco import SUMMARY, coco_photos


def load_selection(folder: Path, cfg: Row) -> tuple[list[Row], list[str]]:
    Guard.assert_trainable("LaSCo train selection", folder)
    for name, expected in cfg["inputs_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Unexpected WeMM Quick Save: {name}")
    queries, gallery = read(folder / "lasco_queries.json"), read(folder / "lasco_gallery.json")
    Guard.assert_no_eval_overlap("LaSCo train selection", gallery)
    ids = set(gallery)
    if (len(gallery) != len(ids) or len(ids) != cfg["gallery"] or len(queries) != cfg["queries"]
            or len({q["query_id"] for q in queries}) != len(queries)):
        raise ValueError("Incomplete or duplicate WeMM roster")
    for q in queries:
        ref, = q["reference_ids"]
        target, = q["positive_ids"]
        if (q["source"] != "LaSCo" or q["original_split"] != "train" or q["target_rank"] < 1
                or ref == target or not {ref, target} <= ids):
            raise ValueError(f"Invalid LaSCo query: {q['query_id']}")
    return queries, gallery


def mine(queries: list[Row], gallery: list[str], paths: dict[str, str], cfg: Row, out: Path, report: Row) -> list[Row]:
    from src.indexing.faiss_index import OfflineVectorIndex

    settings = cfg["throughput"]
    batch = settings["tiers"][0]["s1_batch"]
    stats: Row = {}
    start = time.monotonic()
    model, processor = s1.load_s1(s1.model_snapshot(s1.S1_MODEL, s1.S1_REVISION))
    report["s1_audit"] = s1.audit_model("offline_mining_s1", s1.S1_MODEL, "MIT", 7_570_000_000, model)
    report["s1_load_sec"] = time.monotonic() - start
    files = [paths[i] for i in gallery]
    start = time.monotonic()
    photos = s1.s1_encode(model, processor, files, batch, "LaSCo gallery", settings=settings, report=stats)
    index = OfflineVectorIndex()
    report["indexing"] = index.build(gallery, files, photos, time.monotonic() - start)
    if index.backend_used != "faiss_FlatIP":
        raise RuntimeError("Expected FAISS FlatIP")
    np.save(out / "gallery_embeddings.npy", index.embeddings)
    write_json(out / "gallery_ids.json", gallery)
    start = time.monotonic()
    vectors = s1.s1_encode(model, processor, [paths[q["reference_ids"][0]] for q in queries], batch, "LaSCo queries",
                           [q["modification_text"] for q in queries], settings, stats)
    report.update(query_encoding_sec=time.monotonic() - start, s1_batches=stats)
    np.save(out / "query_embeddings.npy", vectors)
    start = time.monotonic()
    pools = []
    for q, vector in zip(queries, vectors, strict=True):
        ids, scores = index.search(vector, top_k=cfg["depth"], exclude_ids=set(q["reference_ids"]))
        if (len(ids) != cfg["depth"] or len(set(ids)) != len(ids) or set(ids).intersection(q["reference_ids"])
                or len(scores) != len(ids) or not np.isfinite(scores).all()):
            raise ValueError(f"Invalid S1 shortlist: {q['query_id']}")
        pools.append({**q, "s1_ids": ids, "s1_scores": scores.tolist()})
    report["search_sec"] = time.monotonic() - start
    write_rows(out / "s1_top50.jsonl", pools)
    return pools


def score(pools: list[Row], paths: dict[str, str], reranker: Any, cfg: Row, out: Path, report: Row) -> None:
    """Score targets and nine distinct alternatives, then only the surviving queries."""
    scores: dict[str, dict[str, float]] = {q["query_id"]: {} for q in pools}
    rounds: list[Row] = []
    report.update(rounds=rounds, pairs=0, complete=False)

    def target(q: Row) -> str:
        return q["positive_ids"][0]

    def alternatives(q: Row) -> list[str]:
        return [i for i in q["s1_ids"] if i != target(q)]

    def above(q: Row) -> int:
        values = scores[q["query_id"]]
        return sum(v > values[target(q)] for v in values.values())

    def batch(name: str, pending: list[tuple[Row, list[str]]]) -> None:
        if not pending:
            return
        started = time.monotonic()
        stats: Row = {}
        jobs = [([paths[i] for i in q["reference_ids"]], q["modification_text"], [paths[i] for i in ids])
                for q, ids in pending]
        results = s1.score_jobs(reranker, jobs, cfg, stats)
        pairs = 0
        for n, ((q, ids), values) in enumerate(zip(pending, results, strict=True), 1):
            done = scores[q["query_id"]]
            if (len(ids) != len(values) or len(set(ids)) != len(ids) or done.keys() & set(ids)
                    or not all(0 <= v <= 1 for v in values)):
                raise ValueError(f"Invalid or repeated scores: {q['query_id']}")
            done.update(zip(ids, values, strict=True))
            pairs += len(ids)
            if n % 100 == 0 or n == len(pending):
                print(f"{name}: {n}/{len(pending)}, {pairs} pairs in {time.monotonic() - started:.1f}s", flush=True)
        rounds.append(dict(name=name, queries=len(jobs), pairs=pairs, seconds=time.monotonic() - started, stats=stats))
        report["pairs"] += pairs
        write_json(out / "run.json", report)

    batch("target", [(q, [target(q)]) for q in pools])
    passed = [q for q in pools if scores[q["query_id"]][target(q)] >= cfg["min_target"]]
    report["passed_target"] = len(passed)
    batch("probe", [(q, alternatives(q)[:cfg["probe"]]) for q in passed])
    eligible = [q for q in passed if above(q) <= cfg["max_above"]]
    chosen = sorted(eligible, key=lambda q: q["target_rank"] == 1)[:cfg["keep"]]
    selected = {q["query_id"] for q in chosen}
    report.update(eligible=len(eligible), selected=len(chosen), shortfall=cfg["keep"] - len(chosen),
                  selected_wemm_top1=sum(q["target_rank"] == 1 for q in chosen),
                  selected_target_outside_s1=sum(target(q) not in q["s1_ids"] for q in chosen))
    write_rows(out / "screening.jsonl", (
        {"query_id": q["query_id"], "target_score": scores[q["query_id"]][target(q)],
         "probe_scores": list(scores[q["query_id"]].values())[1:],
         "above": above(q) if len(scores[q["query_id"]]) > 1 else None, "selected": q["query_id"] in selected}
        for q in pools))
    print(f"{len(passed)} passed target, {len(eligible)} eligible, {len(chosen)} selected", flush=True)

    def save_selected() -> None:
        write_rows(out / "teacher_scores.jsonl", (
            {**{k: v for k, v in q.items() if k not in ("s1_ids", "s1_scores")},
             "candidate_ids": list(scores[q["query_id"]]), "scores": list(scores[q["query_id"]].values())}
            for q in chosen))
        write_json(out / "run.json", report)

    save_selected()
    size = cfg["round_size"]
    for n, offset in enumerate(range(cfg["probe"], cfg["depth"], size), 1):
        pending = [(q, ids) for q in chosen if (ids := alternatives(q)[offset:offset + size])]
        if pending:
            batch(f"round_{n}", pending)
            save_selected()
    if any(scores[q["query_id"]].keys() != {target(q), *q["s1_ids"]} for q in chosen):
        raise RuntimeError("Incomplete teacher coverage")
    report["complete"] = len(chosen) == cfg["keep"]
    write_json(out / "run.json", report)


def run(cfg: Row, inputs: Path, out: Path) -> None:
    import torch
    from src.models.reranker import CrossModalReranker

    started = time.monotonic()
    torch.set_num_threads(4)
    folder, = [p.parent for p in inputs.rglob("lasco_queries.json")]
    staged, = [p.parent for p in inputs.rglob(SUMMARY)]
    queries, gallery = load_selection(folder, cfg)
    Guard.assert_trainable("LaSCo train photos", staged)
    out.mkdir(parents=True, exist_ok=True)
    report: Row = dict(config=cfg, gpu=torch.cuda.get_device_name(), complete=False, teacher_only=True,
                       valid_for_submission=False, train_eligible=False, s1_revision=s1.S1_REVISION,
                       reranker_revision=s1.RERANKER_REVISION, dtype=s1.PRECISION)
    Path("/kaggle/temp").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="/kaggle/temp") as scratch:
        photos = coco_photos(staged, Path(scratch))
        paths = {i: photos[i] for i in gallery}
        print(f"Verified {len(queries)} queries and {len(paths)} gallery images", flush=True)
        pools = mine(queries, gallery, paths, cfg, out, report)
        report["s1_peak_bytes"] = torch.cuda.max_memory_allocated()
        write_json(out / "run.json", report)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        reranker = CrossModalReranker(str(s1.model_snapshot(s1.RERANKER_MODEL, s1.RERANKER_REVISION)),
                                      dtype=s1.PRECISION, batch_size=cfg["throughput"]["tiers"][0]["pairs"],
                                      allow_fallback=False)
        if reranker.using_fallback:
            raise RuntimeError("Expected the real 8B teacher")
        report["reranker_audit"] = s1.audit_model("offline_mining_reranker", s1.RERANKER_MODEL, reranker.license_name,
                                                  s1.RERANKER_DECLARED_PARAMS, reranker.torch_module)
        report.update(reranker_load_sec=time.monotonic() - start, fallback_mode=False)
        score(pools, paths, reranker, cfg, out, report)
        report["reranker_peak_bytes"] = torch.cuda.max_memory_allocated()
    report["seconds"] = time.monotonic() - started
    report["files_sha256"] = {p.name: sha(p) for p in out.iterdir() if p.name != "run.json"}
    write_json(out / "run.json", report)
    print(f"Scored {report['pairs']} pairs, selected {report['selected']}, shortfall {report['shortfall']}", flush=True)
