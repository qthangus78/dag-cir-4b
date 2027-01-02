"""V12-D scores the 20 photos of a third search, 50 + 20 + 20. Nothing is trained and nothing is chosen here.

The photos were found locally from stored vectors and stored V12-D scores, with the pull of the second search and no new setting.
precheck: digests of the finished runs and every photo folder
pinpoint: the pairs of the 7,635 queries, whole reference groups in a random order. No label is read (DR-02)
"""

from __future__ import annotations

import base64
import json
import lzma
from pathlib import Path
import time
from typing import Any

import numpy as np

import wemm_v12d_eval as pair
from cluster_rounds import clusters, digest
from lora_data import Row, read, save, sha
from round_scores import fill
from wemm_lora_plan import settings, total_parameters
from wemm_rounds_eval import precheck

NEW, CHUNK, SEED = 20, 300, 42


def pack_rows(rows: np.ndarray) -> str:
    """Sorted gallery positions per query as gaps, compressed. The order inside the 20 photos does not matter for the scores."""
    return base64.b85encode(lzma.compress(np.diff(np.sort(rows, axis=1), axis=1, prepend=0).astype("<i4").T.tobytes(), preset=9)).decode()


def unpack_rows(text: str) -> np.ndarray:
    return np.cumsum(np.frombuffer(lzma.decompress(base64.b85decode(text)), "<i4").reshape(NEW, -1).T, axis=1)


def candidates(path: Path, name: str, queries: list[str], gallery: list[str]) -> np.ndarray:
    """The stored rows, only for the same queries and the same gallery order."""
    stored = read(path)[name]
    if digest(queries) != stored["queries"] or digest(gallery) != stored["gallery"]:
        raise ValueError(f"Other {name} queries or gallery")
    rows = unpack_rows(stored["rows"])
    if rows.shape != (len(queries), NEW) or rows.min() < 0 or rows.max() >= len(gallery) or any(len(set(r)) != NEW for r in rows.tolist()):
        raise ValueError(f"Invalid {name} candidates")
    return rows


def pinpoint(folders: dict[str, Path], file: Path, scratch: Path, out: Path, deadline: float) -> None:
    import torch
    from types import SimpleNamespace

    from embed_lora_pinpoint import unpack

    release = pair.release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")
    gallery = read(folders["v2d"] / pair.VECTORS / "ids.json")["gallery"]
    rows = candidates(file, "pinpoint", [r["query_id"] for r in release], gallery)
    place = {r["query_id"]: n for n, r in enumerate(release)}
    groups = list(clusters(release).values())
    order = [place[q] for g in np.random.default_rng(SEED).permutation(len(groups)) for q in groups[g]]
    images, shards, folder = scratch / "pinpoint_photos", folders["mirror"] / "images", out / "pinpoint_DO_NOT_SUBMIT"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".cs419_eval_only").touch()
    unpack(shards, {i for r in release for i in r["reference_ids"]}, images)
    scorer, log = pair.open_v12d(folders, scratch, scratch / "scores"), folder / "p_yes_third.jsonl"
    log.write_text("", encoding="utf-8")

    def record(n: int, chosen: list[str]) -> Any:
        r = pair.text_record(release[n], {i: str(images / f"{i}.jpg") for i in release[n]["reference_ids"]}, plain=True)
        r.candidate_ids, r.candidate_paths = chosen, [str(images / f"{i}.jpg") for i in chosen]
        r.stage1_scores = r.max_ref_sims = [0.0] * len(chosen)   # the scorer reads photos and text only
        return r

    known, held = pair.read_scores(folders["v12d"] / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl"), {}
    for q, i in known:
        held.setdefault(q, []).append(i)
    trial = [record(place[q], held[q][:50]) for q in list(held)[::len(held) // 40]]
    unpack(shards, {i for r in trial for i in r.candidate_ids}, images)
    gap = pair.check_scorer(scorer, trial, known, settings()["max_score_gap"])
    report: Row = dict(mean_gap=gap, queries=len(release), new=NEW, seed=SEED, scored=[], complete=False, parameters=total_parameters("lora", settings()),
                       gpu=torch.cuda.get_device_name(), labels_read=False, fallback_mode=False, valid_for_submission=False)
    start = time.monotonic()
    for at in range(0, len(order), CHUNK):
        if time.monotonic() > deadline:   # whole chunks only: a partial run is a random sample of reference groups
            break
        records = [record(n, [gallery[k] for k in rows[n]]) for n in order[at:at + CHUNK]]
        fill(SimpleNamespace(p_yes={}), records, scorer, shards, images, log, f"PinPoint {at}")
        report["scored"] += [r.query_id for r in records]
        report.update(complete=len(report["scored"]) == len(release), seconds=round(time.monotonic() - start, 1), scores_sha256=sha(log))
        save(folder / "run.json", report)


def main(stage: str, arguments: str) -> None:
    import torch

    a: Row = json.loads(arguments)
    torch.set_num_threads(4)
    folders, scratch, out = {k: Path(v) for k, v in a["folders"].items()}, Path(a["scratch"]), Path(a["out"])
    for path in (scratch, out):
        path.mkdir(parents=True, exist_ok=True)
    pack, file = (Path(a["pack"][0]), a["pack"][1]), Path(a["candidates"])
    if stage == "precheck":
        precheck(folders, *pack, a["files"], out)
    elif stage == "pinpoint":
        pinpoint(folders, file, scratch, out, time.monotonic() + 60 * a["stop_minutes"])
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
