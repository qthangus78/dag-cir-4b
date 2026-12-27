"""Offline S1 top 50 and incremental 8B scoring. Both matrices use explicit row IDs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any
from zipfile import ZipFile

import numpy as np

import cir_s1_mining as s1
from cir_labels_core import canonical, rows, write_json, write_rows
from external_mining import combine_references
from lora_data import Guard, Row, read, sha

ARCHIVES = {"round1": "embed_teacher_input.bin", "supplement": "fashioniq-addition.bin", "own": "embed_lora_input.bin"}


def locate(root: Path, cfg: Row) -> dict[str, Path]:
    names = {v: k for k, v in ARCHIVES.items()} | {"s1_top50.bin": "pack"}
    if "resume_sha256" in cfg:
        names["s1_top50.jsonl"] = "previous"
    else:
        names["s1_train_30290.npy"] = "vectors"
    if cfg["part"]:
        names["new_gallery.npy"] = "new"
    found = {}
    for folder, dirs, files in os.walk(root):
        here = Path(folder)
        if cfg["train"] in dirs:
            if "train" in found:
                raise ValueError("Duplicate train split")
            # The parent also contains a marked validation split.
            found["train"] = here / cfg["train"]
            dirs.clear()
        for name in names.keys() & set(files):
            if names[name] in found:
                raise ValueError(f"Duplicate input {name}")
            found[names[name]] = here / name
    if missing := {"train", *names.values()} - found.keys():
        raise FileNotFoundError(f"Missing inputs: {missing}")
    for path in found.values():
        Guard.assert_trainable("S1 train roster", path)
    if sha(found["pack"]) != cfg["roster_sha256"]:
        raise ValueError("Roster checksum mismatch")
    return found


def load_photos(data: Row, inputs: dict[str, Path], scratch: Path, queries: list[Row]) -> dict[str, str]:
    used = {i for q in queries for i in q["reference_ids"]}
    for name in {q["pool"] for q in queries}:
        used.update(data["pools"][name])
    Guard.assert_no_eval_overlap("S1 train photos", used)
    Guard.assert_no_eval_overlap("S1 train photos", {i.split(":", 1)[-1] for i in used})
    files = {i: data["files"][i] for i in used}
    if any(Path(p).is_absolute() or ".." in Path(p).parts for _, p in files.values()):
        raise ValueError("Invalid photo path")
    if sha(inputs["own"]) != data["pack_sha256"]:
        raise ValueError("Unexpected embedder photo pack")
    # Base photos live alongside the train manifest, under CIRR/ and external_cir/.
    roots = {"base": inputs["train"].parent}
    for name in ARCHIVES:
        wanted = sorted({p for pack, p in files.values() if pack == name})
        roots[name] = scratch / name
        with ZipFile(inputs[name]) as archive:
            archive.extractall(roots[name], wanted)
    paths = {i: str(roots[pack] / p) for i, (pack, p) in files.items()}

    def check_photo(path: str) -> bool:
        Guard.assert_trainable("S1 train photos", path)
        return os.path.isfile(path)

    with ThreadPoolExecutor(32) as pool:
        lost = [i for i, ok in zip(paths, pool.map(check_photo, paths.values()), strict=True) if not ok]
    if lost:
        raise FileNotFoundError(f"{len(lost)} missing photos: {lost[:3]}")
    return paths


def retrieve(queries: list[Row], data: Row, paths: dict[str, str], inputs: dict[str, Path],
             cfg: Row, out: Path, report: Row) -> list[Row]:
    from src.indexing.faiss_index import OfflineVectorIndex

    if sha(inputs["vectors"]) != data["matrix_sha256"]:
        raise ValueError("Unexpected S1 matrix")
    cached = np.load(inputs["vectors"], mmap_mode="r")
    vectors = dict(zip(data["cache_ids"], cached, strict=True))
    new_ids = data["new_ids"]
    settings = cfg["throughput"]
    batch = settings["tiers"][0]["s1_batch"]
    start = time.monotonic()
    model, processor = s1.load_s1(s1.model_snapshot(s1.S1_MODEL, s1.S1_REVISION))
    report["s1_audit"] = s1.audit_model("offline_mining_s1", s1.S1_MODEL, "MIT", 7_570_000_000, model)
    report["s1_load_sec"] = time.monotonic() - start
    stats: Row = {}
    start = time.monotonic()
    if cfg["part"] == 0:
        fresh = s1.s1_encode(model, processor, [paths[i] for i in new_ids], batch, "new gallery", settings=settings, report=stats)
        np.save(out / "new_gallery.npy", fresh)
        write_json(out / "new_gallery.json", dict(ids=new_ids, sha256=sha(out / "new_gallery.npy"),
                   roster=cfg["roster_sha256"], revision=s1.S1_REVISION))
    else:
        info = read(inputs["new"].with_suffix(".json"))
        if info != dict(ids=new_ids, sha256=sha(inputs["new"]), roster=cfg["roster_sha256"], revision=s1.S1_REVISION):
            raise ValueError("Part 1 gallery mismatch")
        fresh = np.load(inputs["new"], mmap_mode="r")
    if (set(new_ids) & vectors.keys() or fresh.shape != (len(new_ids), cached.shape[1])
            or not np.allclose(np.linalg.norm(fresh, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid new vectors")
    vectors.update(zip(new_ids, fresh, strict=True))
    report.update(encoded_images=0 if cfg["part"] else len(new_ids), gallery_sec=time.monotonic() - start)
    indexes, report["indexing"] = {}, {}
    for name in sorted({q["pool"] for q in queries}):
        ids = data["pools"][name]
        index = OfflineVectorIndex()
        report["indexing"][name] = index.build(ids, [paths[i] for i in ids], np.stack([vectors[i] for i in ids]))
        if index.backend_used != "faiss_FlatIP":
            raise RuntimeError("Expected FAISS FlatIP")
        indexes[name] = index
    start = time.monotonic()
    pairs = [(paths[i], q["modification_text"].replace("<image>", "")) for q in queries for i in q["reference_ids"]]
    raw = s1.s1_encode(model, processor, [p for p, _ in pairs], batch, "references", [t for _, t in pairs], settings, stats)
    encoded = combine_references(queries, raw)
    report.update(query_encoding_sec=time.monotonic() - start, s1_batches=stats)
    np.save(out / "query_embeddings.npy", encoded)
    write_json(out / "query_ids.json", [q["query_id"] for q in queries])
    start = time.monotonic()
    pools = []
    for q, vector in zip(queries, encoded, strict=True):
        refs = set(q["reference_ids"])
        ids, scores = indexes[q["pool"]].search(vector, top_k=cfg["depth"], exclude_ids=refs)
        if (len(ids) != cfg["depth"] or len(set(ids)) != len(ids) or refs.intersection(ids)
                or len(scores) != len(ids) or not np.isfinite(scores).all()):
            raise ValueError(f"Invalid shortlist: {q['query_id']}")
        pools.append({**q, "s1_ids": ids, "s1_scores": scores.tolist()})
    report["search_sec"] = time.monotonic() - start
    write_rows(out / "s1_top50.jsonl", ({k: v for k, v in q.items() if k != "known"} for q in pools))
    return pools


def resume_pools(previous: Path, queries: list[Row], cfg: Row) -> list[Row]:
    """Restore a verified S1 ranking and treat all completed pairs as known."""
    manifest = previous / "run.json"
    Guard.assert_trainable("S1 previous run", previous)
    if sha(manifest) != cfg["resume_sha256"]:
        raise ValueError("Unexpected previous run")
    run = read(manifest)
    if (run["complete"] or run["fallback_mode"] or not run["teacher_only"]
            or run["train_eligible"] or run["valid_for_submission"]
            or run["s1_revision"] != s1.S1_REVISION or run["reranker_revision"] != s1.RERANKER_REVISION
            or run["dtype"] != s1.PRECISION
            or any(run["config"][k] != cfg[k] for k in ("part", "depth", "count", "roster_sha256"))):
        raise ValueError("Incompatible previous run")
    for name in ("s1_top50.jsonl", "teacher_scores.jsonl"):
        if sha(previous / name) != run["files_sha256"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    pools = rows(previous / "s1_top50.jsonl")
    scored = rows(previous / "teacher_scores.jsonl")
    if not 0 < len(scored) == run["scored_queries"] < len(pools) == cfg["count"]:
        raise ValueError("Invalid resume counts")
    for n, (q, pool) in enumerate(zip(queries, pools, strict=True)):
        ids = pool["s1_ids"]
        if (q["split"] != "train" or any(pool[k] != v for k, v in q.items() if k != "known")
                or len(ids) != cfg["depth"] or len(set(ids)) != len(ids) or set(ids).intersection(q["reference_ids"])):
            raise ValueError(f"Resume shortlist mismatch: {q['query_id']}")
        known = pool["known"] = q["known"].copy()
        if n < len(scored):
            row = scored[n]
            if row["query_id"] != q["query_id"] or row["source"] != q["source"] or row["candidate_ids"] != ids:
                raise ValueError(f"Resume score mismatch: {q['query_id']}")
            for i, value in zip(ids, row["scores"], strict=True):
                if not 0 <= value <= 1 or known.setdefault(i, value) != value:
                    raise ValueError(f"Conflicting resume score: {q['query_id']}")
    missing = sum(i not in q["known"] for q in pools for i in q["s1_ids"])
    if missing != run["planned_pairs"] - run["new_pairs"]:
        raise ValueError("Unexpected number of missing pairs")
    return pools


def score(pools: list[Row], paths: dict[str, str], model: Any, cfg: Row, out: Path, report: Row, deadline: float) -> None:
    """Join by (query ID, image ID) across all ranks, including newly promoted images."""
    pending = [[i for i in q["s1_ids"] if i not in q["known"]] for q in pools]
    jobs = [([paths[i] for i in q["reference_ids"]], q["modification_text"], [paths[i] for i in ids])
            for q, ids in zip(pools, pending, strict=True) if ids]
    start = time.monotonic()
    report.update(planned_pairs=sum(map(len, pending)), new_pairs=0, reused_pairs=0, scored_queries=0, batch_stats={})
    print(f"Need {report['planned_pairs']} new scores for {len(pools)} queries", flush=True)
    results = iter(s1.score_jobs(model, jobs, cfg, report["batch_stats"]))
    with (out / "teacher_scores.jsonl").open("w", encoding="utf-8") as stream:
        for n, (q, ids) in enumerate(zip(pools, pending, strict=True), 1):
            if time.monotonic() >= deadline:
                print("Time limit, saving partial results", flush=True)
                break
            values = next(results) if ids else []
            if len(ids) != len(values) or not all(0 <= v <= 1 for v in values):
                raise ValueError(f"Invalid scores for {q['query_id']}")
            scores = q["known"] | dict(zip(ids, values, strict=True))
            ranked = q["s1_ids"]
            stream.write(canonical(dict(query_id=q["query_id"], source=q["source"], candidate_ids=ranked,
                                        scores=[scores[i] for i in ranked], new_ids=ids)) + "\n")
            stream.flush()
            report.update(scored_queries=n, new_pairs=report["new_pairs"] + len(ids),
                          reused_pairs=report["reused_pairs"] + len(ranked) - len(ids))
            if n % 50 == 0 or n == len(pools) or n == 1:
                print(f"{n}/{len(pools)}, {report['new_pairs']} new in {time.monotonic() - start:.1f}s", flush=True)
                write_json(out / "run.json", report)
        else:
            if next(results, None) is not None or report["new_pairs"] != report["planned_pairs"]:
                raise ValueError("8B output count mismatch")
            report["complete"] = True
    report["rerank_sec"] = time.monotonic() - start


def select_queries(parts: list[list[Row]], cfg: Row) -> list[Row]:
    queries = parts[cfg["part"]]
    if cfg["part"] == 1 and any(
        q["source"].casefold() == "merit" or q["query_id"].casefold().startswith("merit:") for q in queries
    ):
        raise ValueError("MERIT queries are excluded from Mixed")
    if (len(queries) != cfg["count"] or len({q["query_id"] for q in queries}) != cfg["count"]
            or any(q["split"] != "train" or not q["reference_ids"] for q in queries)):
        raise ValueError("Unexpected query roster")
    return queries


def run(cfg: Row, root: Path, out: Path) -> None:
    import torch
    from src.models.reranker import CrossModalReranker

    started = time.monotonic()
    torch.set_num_threads(4)
    inputs = locate(root, cfg)
    with ZipFile(inputs["pack"]) as archive:
        data = json.loads(archive.read("roster.json"))
    queries = select_queries(data.pop("parts"), cfg)
    report: Row = dict(config=cfg, gpu=torch.cuda.get_device_name(), complete=False, teacher_only=True,
                       train_eligible=False, valid_for_submission=False, s1_revision=s1.S1_REVISION,
                       reranker_revision=s1.RERANKER_REVISION, dtype=s1.PRECISION)
    out.mkdir(parents=True, exist_ok=True)
    Path("/kaggle/temp").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="/kaggle/temp") as scratch:
        paths = load_photos(data, inputs, Path(scratch), queries)
        print(f"Verified {len(paths)} photos, {len(queries)} queries", flush=True)
        if "previous" in inputs:
            previous = inputs["previous"].parent
            pools = resume_pools(previous, queries, cfg)
            report.update(resumed_queries=read(previous / "run.json")["scored_queries"], encoded_images=0)
            write_rows(out / "s1_top50.jsonl", ({k: v for k, v in q.items() if k != "known"} for q in pools))
        else:
            pools = retrieve(queries, data, paths, inputs, cfg, out, report)
            report["s1_peak_bytes"] = torch.cuda.max_memory_allocated()
        write_json(out / "run.json", report)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        model = CrossModalReranker(str(s1.model_snapshot(s1.RERANKER_MODEL, s1.RERANKER_REVISION)),
                                   dtype=s1.PRECISION, batch_size=cfg["throughput"]["tiers"][0]["pairs"], allow_fallback=False)
        if model.using_fallback:
            raise RuntimeError("Expected the real 8B reranker")
        report["reranker_audit"] = s1.audit_model("offline_mining_reranker", s1.RERANKER_MODEL, model.license_name,
                                                  s1.RERANKER_DECLARED_PARAMS, model.torch_module)
        report.update(reranker_load_sec=time.monotonic() - start, fallback_mode=False)
        score(pools, paths, model, cfg, out, report, started + cfg["time_limit_seconds"])
        report["reranker_peak_bytes"] = torch.cuda.max_memory_allocated()
    report["seconds"] = time.monotonic() - started
    report["files_sha256"] = {p.name: sha(p) for p in out.iterdir() if p.name != "run.json"}
    write_json(out / "run.json", report)
    print({k: report[k] for k in ("complete", "scored_queries", "new_pairs", "reused_pairs")}, flush=True)
