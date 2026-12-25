"""Measure the locked choice of embed_lora.py on the fixed 1,000-query PinPoint sample. Evaluation only (DR-02).

It runs in its own process after training has ended. The training process never receives a PinPoint path. The LoRA, its
strength and the rerank depth come from Visual 1212 and are read here, never changed. The LoRA only moves query vectors,
so the gallery vectors of the earlier PinPoint run stay valid. Stored V10 probabilities of the original top 50 are reused.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
from typing import Any
from zipfile import ZipFile

import numpy as np

from embed_lora import Reranker, Validation, encode_all, load_adapter, load_pipeline, settings
from embed_lora_plan import Row, paired_gain
from lora_data import read, save, sha
from src.data.pinpoint_dataset import OFFICIAL_INDEX, OFFICIAL_PARQUET, PinPointEvalDataset
from src.pipeline.stages import Stage1Record

GALLERY, SAMPLE, RESULT = "pinpoint_gallery_fp16.npy", "pinpoint_sample.json", "metrics_DO_NOT_SUBMIT.json"
CURRENT = "base@50"   # the pipeline before this experiment, already scored on this sample


class Release(PinPointEvalDataset):
    """Photos are unpacked later and only where needed, so paths are not probed."""

    def _resolve_path(self, rel_or_id: str) -> str:
        return str(self.root_dir / "images" / f"{rel_or_id}.jpg")


def steps(best: str) -> list[tuple[str, int]]:
    """The locked choice, then the original model at the same depth as its control. No other setting is scored here."""
    name, depth = best.rsplit("@", 1)
    if best == CURRENT:
        return []
    return [(k, int(depth)) for k in dict.fromkeys((name, "base")) if f"{k}@{depth}" != CURRENT]


def unpack(shards: Path, names: set[str], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, list[str]] = defaultdict(list)
    for name in sorted(names):
        if not (folder / f"{name}.jpg").is_file():
            wanted[name[0]].append(f"{name}.jpg")

    def extract(item: tuple[str, list[str]]) -> None:
        with ZipFile(shards / f"images_{item[0]}.zip") as archive:
            archive.extractall(folder, item[1])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(extract, wanted.items()))


class PinPointSample(Validation):
    """The 1,000 queries with the stored original shortlist and stored V10 probabilities."""

    def __init__(self, release: Path, sample: Row, gallery: np.ndarray, fusion: Row, device: str) -> None:
        import torch

        data = Release(release, for_training=False)
        self.stored = {r.query_id: r for r in map(Stage1Record.from_json, sample["records"])}
        queries = {q.query_id: q for q in data.queries}
        self.queries, self.labels, self.fusion = [queries[i] for i in self.stored], data.qrels, fusion
        self.ids, self.paths = sample["gallery_ids"], [data._resolve_path(i) for i in sample["gallery_ids"]]
        self.place = {i: n for n, i in enumerate(self.ids)}
        self.p_yes = {(q, i): p for q, row in sample["p_yes"].items() for i, p in row.items()}
        if len(self.queries) != 1000 or gallery.shape != (len(self.ids), 2048) or not self.place.keys() <= {c.image_id for c in data.corpus}:
            raise ValueError("Unexpected PinPoint sample")
        self.groups = defaultdict(list)
        for n, q in enumerate(self.queries):
            record = self.stored[q.query_id]
            if record.reference_ids != q.reference_ids:
                raise ValueError(f"The stored shortlist has other references: {q.query_id}")
            record.reference_paths = list(q.reference_paths)
            record.candidate_paths = [self.paths[self.place[i]] for i in record.candidate_ids]
            for name in ("all", f"refs_{len(q.reference_ids)}"):
                self.groups[name].append(n)
        self.gallery = torch.as_tensor(np.asarray(gallery, dtype=np.float32), device=device)
        self.references = {p: self.gallery[self.place[i]] for q in self.queries
                           for i, p in zip(q.reference_ids, q.reference_paths, strict=True)}

    def photos(self, records: list[Stage1Record], depth: int) -> set[str]:
        return {i for r in records for i in (*r.reference_ids, *r.candidate_ids[:depth])}


def run(folders: dict[str, Path], trained: Path, out: Path, scratch: Path, started: float) -> None:
    summary = read(trained / "summary.json") if (trained / "summary.json").is_file() else {"finished": []}
    if "complete" not in summary["finished"]:
        print("PinPoint skipped: the choice on Visual 1212 is not final", flush=True)
        return
    best = summary["verdict"]["best"]
    plan = steps(best) if best else []
    if not plan:
        print("PinPoint skipped: the current pipeline stays, and its result is known", flush=True)
        return
    cfg, name = settings(), best.rsplit("@", 1)[0]
    deadline = started + cfg["pinpoint_stop_minutes"] * 60
    out.mkdir(parents=True, exist_ok=True)
    sample = read(folders["sample"] / SAMPLE)
    release, shards = scratch / "pinpoint", folders["mirror"] / "images"
    release.mkdir(parents=True, exist_ok=True)
    for file, digest in ((OFFICIAL_PARQUET, sample["parquet_sha256"]), (OFFICIAL_INDEX, sample["index_signatures_sha256"])):
        shutil.copyfile(folders["mirror"] / "pinpoint" / file, release / file)
        if sha(release / file) != digest:
            raise ValueError(f"Changed PinPoint release: {file}")
    if sha(folders["sample"] / GALLERY) != sample["gallery_sha256"]:
        raise ValueError("Changed PinPoint gallery vectors")

    pipe, shared, model, _, audit = load_pipeline(folders, cfg)
    if name != "base":
        load_adapter(model, trained / "chosen", summary["chosen_adapter_sha256"])
    val = PinPointSample(release, sample, np.load(folders["sample"] / GALLERY), shared["fusion"], pipe.backbone.device)
    unpack(shards, {i for q in val.queries for i in q.reference_ids}, release / "images")
    asked = [(q.reference_paths, q.modification_text) for q in val.queries]
    depth = max(size for _, size in plan)
    with model.disable_adapter():
        lists = {"base": val.search(encode_all("PinPoint queries", pipe.backbone.encode_queries, asked, cfg["query_batch"]), depth)}
    overlap = float(np.mean([len(set(r.candidate_ids[:50]) & set(val.stored[r.query_id].candidate_ids)) / 50 for r in lists["base"]]))
    print(f"Overlap with the stored top 50: {overlap:.4f}", flush=True)
    if overlap < cfg["evaluation"]["min_overlap"]:
        raise RuntimeError("The embedder does not reproduce the stored PinPoint shortlist")
    if name != "base":
        vectors = encode_all("PinPoint queries with the LoRA", pipe.backbone.encode_queries, asked, cfg["query_batch"])
        np.save(out / "queries.npy", vectors.astype(np.float16))
        lists[name] = val.search(vectors, depth)

    result: Row = {"purpose": "Evaluation of a choice locked on Visual 1212", "valid_for_submission": False, "locked": best,
                   "adapter_sha256": summary.get("chosen_adapter_sha256"), "parameters": audit, "overlap": round(overlap, 4),
                   "stage1": {k: val.measure([r.candidate_ids for r in v])[0] for k, v in lists.items()}, "final": {}}
    points: dict[str, np.ndarray] = {}
    shared_photos = [tuple(q.reference_ids) for q in val.queries]   # up to 89 queries use the same references

    def record(key: str, rankings: list[list[str]]) -> None:
        result["final"][key], points[key] = val.measure(rankings)
        same_depth = f"base@{key.rsplit('@', 1)[1]}"
        for other, reference in ((key, CURRENT), (key, same_depth), (best, key)):
            if other in points and reference in points and other != reference and reference.startswith("base@"):
                result["final"][other].setdefault("gain_over", {})[reference] = paired_gain(
                    points[other], points[reference], cfg["evaluation"]["bootstrap"], cfg["seed"], shared_photos)
        result["minutes"] = round((time.monotonic() - started) / 60, 1)
        save(out / RESULT, result)
        save(out / f"ranking_{key}.json", {q.query_id: r for q, r in zip(val.queries, rankings, strict=True)})
        print("PinPoint", key, result["final"][key], flush=True)

    record(CURRENT, val.fuse(list(val.stored.values()), 50))
    reranker = Reranker(pipe, cfg["scorer"], scratch, out)
    trial = [val.stored[q.query_id] for q in (*val.queries[:2], *[q for q in val.queries if len(q.reference_ids) > 1][:2])]
    unpack(shards, val.photos(trial, 50), release / "images")
    gaps = [abs(p - val.p_yes[key]) for key, p in reranker.score([(r, list(range(50))) for r in trial]).items()]
    print(f"V10 check: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
    if np.mean(gaps) > cfg["evaluation"]["max_score_gap"]:
        raise RuntimeError("V10 does not reproduce its stored PinPoint scores")
    for label, size in plan:
        unpack(shards, val.photos(lists[label], size), release / "images")
        if not reranker.fill(f"PinPoint {label}@{size}", val, lists[label], size, deadline):
            break
        record(f"{label}@{size}", val.fuse(lists[label], size))
    print("PinPoint finished", json.dumps({k: v["all"] for k, v in result["final"].items()}), flush=True)
