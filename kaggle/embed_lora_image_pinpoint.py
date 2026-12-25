"""Measure the locked choice of embed_lora_image.py on the fixed 1,000-query PinPoint sample. Evaluation only (DR-02).

It runs in its own process after training has ended and changes no choice. The image LoRA moves the photos, so the whole
gallery is encoded again. The query vectors and V10 probabilities of the first run stay valid.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

from embed_lora import Reranker, encode_all, load_adapter, load_pipeline
from embed_lora_image import QUERY, settings
from embed_lora_pinpoint import CURRENT, GALLERY, RESULT, SAMPLE, PinPointSample, unpack
from embed_lora_plan import Row, paired_gain
from lora_data import read, save, sha
from src.data.pinpoint_dataset import OFFICIAL_INDEX, OFFICIAL_PARQUET


def add_scores(p_yes: dict[tuple[str, str], float], file: Path) -> None:
    for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else ():
        query_id, image_id, p = json.loads(line)
        p_yes[query_id, image_id] = p


def move_gallery(val: Any, vectors: np.ndarray) -> None:
    """Use new photo vectors. References are gallery photos, so their vectors change with it."""
    import torch

    val.gallery = torch.as_tensor(vectors, device=val.gallery.device)
    val.references = {p: val.gallery[val.place[i]] for q in val.queries for i, p in zip(q.reference_ids, q.reference_paths, strict=True)}


def run(folders: dict[str, Path], trained: Path, out: Path, scratch: Path, started: float) -> None:
    summary = read(trained / "summary.json") if (trained / "summary.json").is_file() else {"finished": []}
    best = summary["verdict"]["best"] if "complete" in summary["finished"] else None
    if not best or best.startswith(f"{QUERY}@"):
        print("PinPoint skipped: no image LoRA was accepted on Visual 1212", flush=True)
        return
    cfg, (name, size) = settings(), best.rsplit("@", 1)
    depth, deadline = int(size), started + cfg["pinpoint_stop_minutes"] * 60
    out.mkdir(parents=True, exist_ok=True)
    sample, release = read(folders["sample"] / SAMPLE), scratch / "pinpoint"
    release.mkdir(parents=True, exist_ok=True)
    for file, digest in ((OFFICIAL_PARQUET, sample["parquet_sha256"]), (OFFICIAL_INDEX, sample["index_signatures_sha256"])):
        shutil.copyfile(folders["mirror"] / "pinpoint" / file, release / file)
        if sha(release / file) != digest:
            raise ValueError(f"Changed PinPoint release: {file}")

    pipe, shared, model, _, _ = load_pipeline(folders, cfg)
    val = PinPointSample(release, sample, np.load(folders["sample"] / GALLERY), shared["fusion"], pipe.backbone.device)
    add_scores(val.p_yes, folders["query_pinpoint"] / "p_yes_new.jsonl")
    stored = folders["query_pinpoint"] / "queries.npy"
    if stored.is_file():
        queries = np.load(stored).astype(np.float32)
    else:   # the first run stopped before it stored them
        load_adapter(model, folders["query_adapter"], summary["query_lora"]["sha256"])
        unpack(folders["mirror"] / "images", {i for q in val.queries for i in q.reference_ids}, release / "images")
        queries = encode_all("PinPoint queries", pipe.backbone.encode_queries, [(q.reference_paths, q.modification_text) for q in val.queries], cfg["query_batch"])
    load_adapter(model, trained / "chosen", summary["chosen_adapter_sha256"])
    lists = {QUERY: val.search(queries, depth)}
    unpack(folders["mirror"] / "images", set(val.ids), release / "images")
    print(f"PinPoint photos unpacked at {(time.monotonic() - started) / 60:.1f} min", flush=True)
    vectors = encode_all("PinPoint gallery", pipe.backbone.encode_images, val.paths, cfg["embed_batch"])
    np.save(out / "gallery_fp16.npy", vectors.astype(np.float16))
    move_gallery(val, vectors)
    lists[name] = val.search(queries, depth)

    result: Row = {"purpose": "Evaluation of a choice locked on Visual 1212", "valid_for_submission": False, "locked": best,
                   "adapters": {"query": summary["query_lora"], "image": summary["chosen_adapter_sha256"]}, "parameters": summary["parameters"],
                   "stage1": {k: val.measure([r.candidate_ids for r in v])[0] for k, v in lists.items()}, "final": {}, "gain_over": {}}
    values: dict[str, np.ndarray] = {}
    reranker = Reranker(pipe, cfg["scorer"], scratch, out)
    references = [tuple(q.reference_ids) for q in val.queries]   # up to 89 queries use the same references
    for key, records in ((CURRENT, list(val.stored.values())), (f"{QUERY}@{depth}", lists[QUERY]), (best, lists[name])):
        limit = int(key.rsplit("@", 1)[1])
        if not reranker.fill(f"PinPoint {key}", val, records, limit, deadline):
            break
        rankings = val.fuse(records, limit)
        result["final"][key], values[key] = val.measure(rankings)
        if key == best:
            result["gain_over"] = {k: paired_gain(values[best], v, cfg["evaluation"]["bootstrap"], cfg["seed"], references)
                                   for k, v in values.items() if k != best}
        result["minutes"] = round((time.monotonic() - started) / 60, 1)
        save(out / RESULT, result)
        save(out / f"ranking_{key}.json", {q.query_id: r for q, r in zip(val.queries, rankings, strict=True)})
        print("PinPoint", key, result["final"][key], flush=True)
    print("PinPoint finished", json.dumps({k: v["all"] for k, v in result["final"].items()}), result["gain_over"], flush=True)
