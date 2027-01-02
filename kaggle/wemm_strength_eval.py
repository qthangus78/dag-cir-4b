"""Reranker LoRA V12-D at strength 0.5 and 0.75 against 1.0, behind the query LoRA V2-D. Nothing is trained.

Every strength is measured with 70 scored photos per query, found by one search or by two searches of 50 + 20 (wemm_rounds_eval.pulled).
One search of 70 tied with 80 on validation and needs 12.5% fewer scores.

precheck: files of the four finished runs, and every photo of the later steps
compare:  both new strengths score the same 70 photos of the 1,403 validation queries, then the few new photos of their own second
          search. Then one of the six settings is locked
pinpoint: only after lock.json exists. All six settings rank the fixed 1,000 queries as a report. No PinPoint label is read (DR-02)

Strength 1.0 is not scored again: its scores are stored. The vision tower is not changed by the LoRA, so both strengths score a
group of queries one after the other and read its photos once.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import wemm_rounds_eval as rounds
import wemm_v12d_eval as pair
from lora_data import Row, read, save, sha
from wemm_lora_eval import LOCK, Bench, run_queries
from wemm_lora_plan import settings, total_parameters

USUAL = "s100"
LEVELS = {USUAL: 1.0, "s075": 0.75, "s050": 0.5}
DEPTH, GROUP = 70, 8                            # photos per query with one search. Queries scored together
TOP70_OVERALL, MAX_CHANGE = 0.566928, 0.0005    # strength 1.0, measured by the previous run on the same queries
PULL, COSINE = 0.25, "original"                 # second search, picked on validation by the previous run
SETTINGS = (*LEVELS, *(f"{level}_round" for level in LEVELS))
MIN_EFFECT = 0.001                              # mean change of P(yes). Below it the strength was not applied

Scores = dict[str, pair.Scores]


def adapter_scale(folder: Path) -> Row:
    stored = read(folder / "adapter_config.json")
    return {"alpha": stored["lora_alpha"], "rank": stored["r"]}


def use_level(reranker: Any, value: float, scale: Row) -> None:
    from embed_lora import set_strength

    set_strength(reranker.scorer.model, value, scale)


def second_lists(view: Any, first: list[Any], vectors: np.ndarray, scores: Scores) -> dict[str, list[Any]]:
    """Photos of the second search. Every strength moves the query with its own scores of the first photos."""
    lists = {}
    for level in LEVELS:
        view.p_yes = scores[level]
        lists[level] = rounds.pulled(view, first, vectors, PULL)[COSINE]
    return lists


def score_levels(name: str, lists: dict[str, list[Any]], scores: Scores, reranker: Any, scale: Row, folder: Path, deadline: float) -> int:
    """Score every missing pair of the list of every strength. Returns the number of queries that are complete at all of them."""
    total = len(lists[USUAL])
    started, new, seen = time.monotonic(), dict.fromkeys(LEVELS, 0), 0
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for at in range(0, total, GROUP):
            if time.monotonic() > deadline:
                print(f"{name}: stopped at the time limit, {seen}/{total} queries", flush=True)
                break
            for level, value in LEVELS.items():
                part, known = lists[level][at:at + GROUP], scores[level]
                jobs = [(r, rows) for r in part if (rows := [n for n, i in enumerate(r.candidate_ids) if (r.query_id, i) not in known])]
                if not jobs:
                    continue
                use_level(reranker, value, scale)
                found = reranker.score(jobs)
                known.update(found)
                new[level] += len(found)
                with (folder / f"p_yes_{level}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items())
            seen = min(at + GROUP, total)
            if at // GROUP % 20 == 0:
                print(f"{name}: {seen}/{total} queries, new pairs {new}, {time.monotonic() - started:.0f}s", flush=True)
    finally:
        use_level(reranker, LEVELS[USUAL], scale)
    print(f"{name}: {seen}/{total} queries, new pairs {new}, {time.monotonic() - started:.0f}s", flush=True)
    return seen


def effect(records: list[Any], scores: Scores) -> dict[str, float]:
    """Mean change of P(yes) against strength 1.0. A strength that was never applied gives almost none."""
    keys = [(r.query_id, i) for r in records for i in r.candidate_ids]
    found = {level: float(np.mean([abs(scores[level][k] - scores[USUAL][k]) for k in keys])) for level in LEVELS if level != USUAL}
    print("Mean change of P(yes) against strength 1.0", found, flush=True)
    if min(found.values()) < MIN_EFFECT:
        raise RuntimeError(f"A strength was not applied: {found}")
    return {level: round(v, 5) for level, v in found.items()}


def choose(points: dict[str, np.ndarray], records: list[Any], cfg: Row) -> Row:
    """Fixed before the run. Strength 1.0 with one search stays unless another setting has a gain whose lower 95% bound is above 0."""
    from embed_lora_plan import overall, paired_gain
    from wemm_trial import cluster

    if points.keys() != set(SETTINGS) or any(v.shape != (len(records), 2) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete validation. Refusing to lock a partial comparison.")
    groups = [cluster(r) for r in records]
    tests = {name: paired_gain(points[name], points[USUAL], cfg["bootstrap"], cfg["seed"], groups) for name in SETTINGS if name != USUAL}
    better = [name for name, test in tests.items() if test["low"] > 0]
    chosen = max(better, key=lambda name: float(overall(points[name]))) if better else USUAL
    second = chosen.endswith("_round")
    return dict(chosen=chosen, strength=LEVELS[chosen.removesuffix("_round")], searches=2 if second else 1, overall={n: round(float(overall(v)), 6) for n, v in points.items()}, gain_over_s100=tests,
                locked=True, queries=len(records), reranker="v12d", adapter=pair.ADAPTER, photos_scored=rounds.FIRST + rounds.NEW if second else DEPTH,
                parameters=total_parameters("lora", cfg), valid_for_submission=False)


def compare(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path, deadline: float) -> None:
    import torch

    cfg = settings()
    data, tagged = pair.open_val(pack, expected, folders, scratch)
    refs = {q.query_id: dict(zip(q.reference_ids, q.reference_paths, strict=True)) for q in data.queries}
    stored = {q.query_id: pair.text_record(dict(query_id=q.query_id, reference_ids=q.reference_ids, modification_text=q.modification_text),
                                           refs[q.query_id], plain=True) for q in data.queries}
    if stored.keys() != tagged.keys():
        raise ValueError("Other validation queries")
    unit = lambda v: torch.nn.functional.normalize(v.float(), dim=-1)   # the finished runs stored half precision
    view = pair.open_view(data, stored, folders["rounds"] / "val_vectors")
    view.gallery, view.references = unit(view.gallery), {p: unit(v) for p, v in view.references.items()}
    asked = unit(torch.from_numpy(np.load(folders["v2d"] / "val_queries_lora.npy"))).numpy()
    records = view.search(asked, DEPTH)
    usual = {}
    for key, name in (("v12d", "p_yes_v12d.jsonl"), ("pair", "scores_v12d/p_yes_new.jsonl"), ("rounds", "scores_v12d/p_yes_new.jsonl")):
        usual |= pair.read_scores(folders[key] / name)
    scores: Scores = {level: usual if level == USUAL else {} for level in LEVELS}
    folder = out / "scores_val"
    reranker = pair.open_v12d(folders, scratch, folder)
    checks: Row = {"mean_gap": pair.check_scorer(reranker, records, usual, cfg["max_score_gap"])}
    scale, bench = adapter_scale(folders["v12d"] / "epoch_1"), Bench(view, reranker, out, deadline)
    for searches in (1, 2):
        lists = dict.fromkeys(LEVELS, records) if searches == 1 else second_lists(view, records, asked, scores)
        if score_levels(f"Validation, search {searches}", lists, scores, reranker, scale, folder, deadline) != len(records):
            print("Validation incomplete: nothing is locked", flush=True)
            return
        if searches == 1:
            checks["effect"] = effect(records, scores)
        for level, value in LEVELS.items():
            view.p_yes = scores[level]
            bench.finish(level if searches == 1 else f"{level}_round", lists[level],
                         {"reranker": "v12d", "strength": value, "searches": searches, "photos": len(lists[level][0].candidate_ids), "adapter": pair.ADAPTER})
    measured = read(out / f"val_{USUAL}.json")["metrics"]["all"]["Overall_Score"]
    if abs(measured - TOP70_OVERALL) > MAX_CHANGE:
        raise RuntimeError(f"V2-D with V12-D and {DEPTH} photos gives {measured}, not {TOP70_OVERALL}")
    report = choose({name: np.load(out / "points" / f"{name}.npy") for name in SETTINGS}, records, cfg) | {"checks": checks}
    save(out / LOCK, report)
    print("LOCKED", json.dumps(report, indent=1), flush=True)


def pinpoint(folders: dict[str, Path], scratch: Path, out: Path, deadline: float) -> None:
    """Report only. The setting was locked on validation before this step."""
    if not (out / LOCK).is_file() or read(out / LOCK).get("locked") is not True:
        print("PinPoint skipped: nothing is locked", flush=True)
        return
    from embed_lora_pinpoint import unpack

    locked, cfg = read(out / LOCK), settings()
    folder, images = out / "pinpoint_DO_NOT_SUBMIT", scratch / "pinpoint_photos"
    folder.mkdir(parents=True, exist_ok=True)
    view, first, moved, overlap = rounds.open_pinpoint(folders, images)
    records = rounds.shorten(first, DEPTH)
    unpack(folders["mirror"] / "images", {i for r in records for i in r.candidate_ids}, images)
    scores: Scores = {level: view.p_yes if level == USUAL else {} for level in LEVELS}
    reranker = pair.open_v12d(folders, scratch, folder)
    gap = pair.check_scorer(reranker, records, view.p_yes, cfg["max_score_gap"])
    scale = adapter_scale(folders["v12d"] / "epoch_1")
    report: Row = dict(purpose="Report of a setting locked on validation. Nothing is chosen from these rankings", locked=locked, overlap=round(overlap, 4),
                       mean_gap=gap, labels_read=False, fallback_mode=False, valid_for_submission=False, runs={})
    for searches in (1, 2):
        lists = dict.fromkeys(LEVELS, records)
        if searches == 2:
            lists = second_lists(view, records, moved, scores)
            unpack(folders["mirror"] / "images", {i for found in lists.values() for r in found for i in r.candidate_ids}, images)
        done = score_levels(f"PinPoint, search {searches}", lists, scores, reranker, scale, folder, deadline)
        if searches == 1 and done:
            report["effect"] = effect(records[:done], scores)
        for level, value in LEVELS.items():
            name = level if searches == 1 else f"{level}_round"
            view.p_yes, file = scores[level], folder / f"sample1000_{name}.jsonl"
            with file.open("w", encoding="utf-8") as stream, (folder / "unexpected.jsonl").open("a", encoding="utf-8") as log:
                ranked, new = run_queries(view, lists[level][:done], None, name, None, reranker, cfg, stream, log, float("inf"))
            if new:
                raise RuntimeError(f"{name}: {new} pairs had no score")
            report["runs"][name] = dict(strength=value, searches=searches, complete=ranked == len(records), queries=ranked, file=file.name, sha256=sha(file))
            save(folder / "run.json", report)
        if done != len(records):
            return


def precheck(folders: dict[str, Path], pack: Path, expected: str, files: dict[str, dict[str, str]], out: Path) -> None:
    rounds.precheck(folders, pack, expected, files, out)
    locked = read(folders["rounds"] / LOCK)
    if locked.get("locked") is not True or locked["overall"]["top70"] != TOP70_OVERALL:
        raise ValueError("The earlier run measured another validation score")
    if (locked["pull"], locked["cosine"]) != (PULL, COSINE):
        raise ValueError("The earlier run picked another second search")


def main(stage: str, arguments: str) -> None:
    import torch

    a = json.loads(arguments)
    torch.set_num_threads(4)
    folders, scratch, out = {k: Path(v) for k, v in a["folders"].items()}, Path(a["scratch"]), Path(a["out"])
    for path in (scratch, out):
        path.mkdir(parents=True, exist_ok=True)
    pack, until = (Path(a["pack"][0]), a["pack"][1]), a["start"] + 60 * a["stop_minutes"]
    if stage == "precheck":
        precheck(folders, *pack, a["files"], out)
    elif stage == "compare":
        compare(folders, *pack, scratch, out, until)
    elif stage == "pinpoint":
        pinpoint(folders, scratch, out, until)
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
