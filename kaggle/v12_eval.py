"""Validation and report steps of LoRA V12 and V12-D. Each one runs in its own process, never inside the training process.

precheck:  every photo and list of the later steps must be there before training starts
validate:  V12 scores the stored WeMM lists of the 1,403 validation queries and is compared with the stored V10 scores
pinpoint:  only after lock.json exists, V12 scores the fixed 1,000 PinPoint queries. No PinPoint label is read here (DR-02)
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from lora_data import Row, read, save
from lora_v11_plan import settings
from lora_v11_train import ADAPTER
from v11_eval import LOCK, Lists, everything, lists_for, load_reranker, open_pack, pinpoint, precheck, register_release, score

Scores = dict[tuple[str, str], float]
RECORDS, BASELINE = "val_wemm_top100.jsonl", "v10_p_yes.jsonl"


def stored(path: Path, rules: Row) -> tuple[bytes, Scores]:
    """The frozen WeMM lists of validation and the V10 score of every photo in them."""
    with ZipFile(path) as archive:
        raw, lines = archive.read(RECORDS), archive.read(BASELINE).splitlines()
    if sha256(raw).hexdigest() != rules["records_sha256"]:
        raise ValueError("Changed WeMM lists")
    scores = {(q, i): p for q, i, p in map(json.loads, lines)}
    wanted = {(r["query_id"], i) for r in map(json.loads, raw.splitlines()) for i in r["candidate_ids"]}
    if len(scores) != len(lines) or scores.keys() != wanted:
        raise ValueError("The V10 scores do not cover the lists exactly")
    return raw, scores


def level(view: Any, scores: Scores) -> dict[str, float]:
    """Mean p_yes of the photos without a correct label. V11 reached 0.89 on LaSCo, which spoiled the fusion."""
    correct = {q.query_id: set(view.labels[q.query_id].positive_ids) for q in view.queries}
    means: dict[str, list[float]] = {i: [] for i in correct}
    for (query, photo), p in scores.items():
        if photo not in correct[query]:
            means[query].append(p)
    per_query = [float(np.mean(means[q.query_id])) for q in view.queries]
    return {name: round(float(np.mean([per_query[n] for n in rows])), 4) for name, rows in sorted(view.groups.items())}


def compare(lists: Lists, old: Scores, new: Scores, rules: Row, seed: int, version: str = "v12") -> Row:
    """The new LoRA against V10 on the same lists. V10 stays unless the gain is larger than sampling noise (ADR 0037)."""
    from embed_lora_plan import paired_gain
    from wemm_trial import cluster

    (before, a), (after, b) = lists.result(old, False), lists.result(new, True)
    if abs(before["all"]["Overall_Score"] - rules["v10_overall"]) > 1e-6:
        raise ValueError(f"The stored V10 scores give {before['all']['Overall_Score']}")
    clusters = [cluster(q) for q in lists.view.queries]
    gain = {name: paired_gain(b[rows], a[rows], rules["bootstrap"], seed, [clusters[n] for n in rows])
            for name, rows in lists.view.groups.items()}
    return {"chosen": version if gain["all"]["low"] > 0 else "v10", "gain_over_v10": gain, "v10": before, version: after,
            "level_of_wrong_photos": {"v10": level(lists.view, old), version: level(lists.view, new)}}


def validate(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float,
             version: str = "v12") -> None:
    cfg, summary = settings(version), read(trained / "summary.json")
    if summary["status"] not in ("full_epoch", "time_truncated"):
        print("Validation skipped: training ended as", summary["status"], flush=True)
        return
    raw, old = stored(folders["val_lists"], cfg["evaluation"])
    records = scratch / RECORDS
    records.write_bytes(raw)
    lists = lists_for(folders, pack, expected, records, scratch)
    model = load_reranker(trained / ADAPTER, (summary["adapter_sha256"], summary["config_sha256"]))
    # One checkpoint and fixed settings: nothing is tuned on these scores, so a slow run may still report PinPoint.
    save(out / LOCK, dict(locked=True, adapter_sha256=summary["adapter_sha256"], config_sha256=summary["config_sha256"]))
    new, done = score(f"{version} validation", model, everything(lists.records[True]), scratch, out / f"p_yes_{version}.jsonl", deadline)
    if not done:
        print("Validation incomplete: no metric is reported", flush=True)
        return
    report = compare(lists, old, new, cfg["evaluation"], cfg["seed"], version)
    save(out / "validation.json", report | dict(
        records_sha256=cfg["evaluation"]["records_sha256"], adapter_sha256=summary["adapter_sha256"], training=summary["status"],
        queries=len(lists.view.queries), depth=cfg["evaluation"]["depth"], fallback_mode=False, valid_for_submission=False))
    print("Chosen", report["chosen"], report["gain_over_v10"]["all"], "level", report["level_of_wrong_photos"], flush=True)


def main(stage: str, folders: dict[str, str], pack: str, expected: str, trained: str, scratch: str, out: str, start: float,
         version: str = "v12") -> None:
    import torch

    torch.set_num_threads(4)
    cfg, places = settings(version), {k: Path(v) for k, v in folders.items()}
    work, output = Path(scratch), Path(out)
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if stage == "precheck":
        raw, _ = stored(places.pop("val_lists"), cfg["evaluation"])
        if {json.loads(r)["query_id"] for r in raw.splitlines()} != {q["query_id"] for q in open_pack(Path(pack), expected)["val"]["queries"]}:
            raise ValueError("The stored lists belong to other queries")
        precheck(places, Path(pack), expected, output)
        register_release(places["mirror"] / "pinpoint")   # the training process then refuses PinPoint photos
    elif stage == "validate":
        validate(places, Path(pack), expected, Path(trained), work, output, start + 60 * cfg["val_stop_minutes"], version)
    elif stage == "pinpoint":
        pinpoint(places, Path(pack), expected, Path(trained), work, output, start + 60 * cfg["pinpoint_stop_minutes"])
    else:
        raise ValueError(stage)
