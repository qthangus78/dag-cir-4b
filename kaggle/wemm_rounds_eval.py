"""Fewer scored photos for the locked pair, query LoRA V2-D with reranker V12-D. Nothing is trained. Each step runs in its own process.

precheck: files of the three finished runs, and every photo of the later steps
encode:   the original WeMM reads the validation photos again (wemm_lora_eval.encode)
compare:  on the 1,403 validation queries, one search with 70, 80 or 100 scored photos needs no new score. The second search moves the query
          vector towards the best photos of the first 50, searches the whole gallery again and adds 20 photos. Its recall is read first, and
          V12-D scores one pull only when it finds more correct photos than one search with 70. Then one setting is locked
pinpoint: only when a cheaper setting won. It ranks the fixed 1,000 queries. No PinPoint label is read (DR-02)
report:   the second search, which validation rejected, on the same 1,000 queries. It reads the finished lock and changes nothing in it
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import wemm_v12d_eval as pair
from lora_data import Row, read, save, sha
from wemm_lora_eval import LOCK, Bench, encode, recall, run_queries
from wemm_lora_plan import settings, shared, total_parameters

ONE = {"top100": 100, "top80": 80, "top70": 70}   # one search: photos that V12-D scores per query
FIRST, NEW = 50, 20                               # two searches: photos scored after each of them
TOP, MIN_P = 10, 0.5                              # the pull uses the best fused photos of the first search that V12-D gives at least this score
PULLS = (0.25, 0.5, 0.75)                         # length of the pull. The query vector has length 1
MARGIN = 0.002                                    # largest loss of Overall against 100 photos, read from the lower 95% bound
PAIR_OVERALL, MAX_CHANGE = 0.566479, 0.0005       # 100 photos, measured by the V2-D with V12-D run


def shorten(records: list[Any], depth: int) -> list[Any]:
    """The same lists with their first `depth` photos."""
    from src.pipeline.stages import Stage1Record

    result = [Stage1Record.from_json(r.to_json()) for r in records]
    for r in result:
        for key in ("candidate_ids", "candidate_paths", "stage1_scores", "max_ref_sims"):
            setattr(r, key, getattr(r, key)[:depth])
    return result


def pulled(view: Any, first: list[Any], vectors: np.ndarray, pull: float, *, depth: int | None = None,
           previous: int | None = None) -> dict[str, list[Any]]:
    """The first photos plus new ones found by query + pull * weighted mean of the best photos. Photos are never pushed away.

    `view` must hold the V12-D scores of the first photos. A query without a photo of at least MIN_P keeps its vector.
    Returns the same photos twice, all with the cosines of the original query or all with those of the moved one.
    """
    import torch
    from src.pipeline.stages import fuse_record

    previous = FIRST if previous is None else previous
    count = NEW if depth is None else depth
    fusion, sides = shared()["fusion"], {"original": [], "moved": []}
    for r, vector in zip(shorten(first, previous), torch.as_tensor(vectors, device=view.gallery.device).float(), strict=True):
        scores = {i: view.p_yes[r.query_id, i] for i in r.candidate_ids}
        best = [c.image_id for c in fuse_record(r, scores, fusion, TOP) if scores[c.image_id] >= MIN_P]
        moved = vector
        if best:
            weights = torch.tensor([scores[i] for i in best], device=vector.device)
            mean = (weights / weights.sum()) @ view.gallery[[view.place[i] for i in best]].float()
            moved = torch.nn.functional.normalize(vector + pull * mean, dim=0)
        line = view.gallery @ moved.to(view.gallery.dtype)
        kept, blocked = [view.place[i] for i in r.candidate_ids], line.clone()
        blocked[kept + [view.place[i] for i in r.reference_ids if i in view.place]] = -2.0
        rows = kept + blocked.topk(count).indices.tolist()
        near = (view.gallery[rows] @ torch.stack([view.references[p] for p in r.reference_paths]).T).amax(dim=1).tolist()
        for name, cosines in (("original", view.gallery[rows] @ vector.to(view.gallery.dtype)), ("moved", line[rows])):
            record = shorten([r], previous)[0]
            record.candidate_ids, record.candidate_paths = [view.ids[n] for n in rows], [view.paths[n] for n in rows]
            record.stage1_scores, record.max_ref_sims = cosines.tolist(), list(near)
            if len(set(record.candidate_ids)) != previous + count or set(record.candidate_ids) & set(r.reference_ids):
                raise RuntimeError(f"Invalid photo list after {previous} candidates: {r.query_id}")
            sides[name].append(record)
    return sides


def choose(points: dict[str, np.ndarray], records: list[Any], cfg: Row) -> Row:
    """Fixed before the run. Two searches must clearly beat one search with as many photos. A cheaper setting may not lose more than MARGIN to 100 photos."""
    from embed_lora_plan import overall, paired_gain
    from wemm_trial import cluster

    if not ONE.keys() <= points.keys() or any(v.shape != (len(records), 2) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete validation. Refusing to lock a partial comparison.")
    groups = [cluster(r) for r in records]
    gain = lambda new, old: paired_gain(points[new], points[old], cfg["bootstrap"], cfg["seed"], groups)
    tests = {f"{name} - top100": gain(name, "top100") for name in points if name != "top100"}
    chosen = "top80" if tests["top80 - top100"]["low"] >= -MARGIN else "top100"
    if "round" in points:
        tests["round - top70"] = gain("round", "top70")
        if tests["round - top70"]["low"] > 0 and tests["round - top100"]["low"] >= -MARGIN:
            chosen = "round"
    return dict(chosen=chosen, overall={n: round(float(overall(v)), 6) for n, v in points.items()}, tests=tests, margin=MARGIN, locked=True,
                queries=len(records), reranker="v12d", adapter=pair.ADAPTER, photos_scored=ONE.get(chosen, FIRST + NEW),
                parameters=total_parameters("lora", cfg), valid_for_submission=False)


def compare(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path, deadline: float) -> None:
    cfg, run = settings(), folders["v2d"]
    data, tagged = pair.open_val(pack, expected, folders, scratch)
    refs = {q.query_id: dict(zip(q.reference_ids, q.reference_paths, strict=True)) for q in data.queries}
    stored = {q.query_id: pair.text_record(dict(query_id=q.query_id, reference_ids=q.reference_ids, modification_text=q.modification_text),
                                           refs[q.query_id], plain=True) for q in data.queries}
    if stored.keys() != tagged.keys():
        raise ValueError("Other validation queries")
    asked = [(q.reference_paths, q.modification_text) for q in data.queries]
    name, strength = pair.ADAPTER.split("@")
    moved = pair.lora_queries(folders, run / "lora", name, [float(strength)], asked)[pair.ADAPTER]
    checks = {"cosine_base": pair.check_vectors(np.load(scratch / "vectors/queries.npy"), np.load(run / "val_queries_base.npy"), "Original queries"),
              "cosine_lora": pair.check_vectors(moved, np.load(run / "val_queries_lora.npy"), "V2-D queries")}
    view = pair.open_view(data, stored, scratch / "vectors")
    first = view.search(moved, ONE["top100"])
    view.p_yes = pair.read_scores(folders["v12d"] / "p_yes_v12d.jsonl") | pair.read_scores(folders["pair"] / "scores_v12d/p_yes_new.jsonl")
    reranker = pair.open_v12d(folders, scratch, out / "scores_v12d")
    checks["mean_gap"] = pair.check_scorer(reranker, first, view.p_yes, cfg["max_score_gap"])
    bench, extra = Bench(view, reranker, out, deadline), {"reranker": "v12d", "adapter": pair.ADAPTER}
    if not bench.score("top100", first):
        print("Validation incomplete: nothing is locked", flush=True)
        return
    lists = {name: shorten(first, depth) for name, depth in ONE.items()}
    for name, records in lists.items():
        bench.finish(name, records, extra | {"photos": ONE[name]})
        measured = read(out / f"val_{name}.json")["metrics"]["all"]["Overall_Score"]
        if name == "top100" and abs(measured - PAIR_OVERALL) > MAX_CHANGE:
            raise RuntimeError(f"V2-D with V12-D gives {measured}, not {PAIR_OVERALL}")
    rounds = {pull: pulled(view, first, moved, pull) for pull in PULLS}
    found = {name: recall(view, records) for name, records in lists.items()} | {f"pull {p}": recall(view, sides["original"]) for p, sides in rounds.items()}
    best = max(PULLS, key=lambda pull: found[f"pull {pull}"]["all"])
    print("Recall before any new score", {k: v["all"] for k, v in found.items()}, "best pull", best, flush=True)
    points, cosine = {name: np.load(out / "points" / f"{name}.npy") for name in ONE}, None
    if found[f"pull {best}"]["all"] > found["top70"]["all"]:
        if not bench.score("round", rounds[best]["original"]):
            print("Validation incomplete: nothing is locked", flush=True)
            return
        values = {}
        for side, records in rounds[best].items():   # the same photos and V12-D scores, all fused with one kind of cosine
            bench.finish(f"round_{side}", records, extra | {"photos": FIRST + NEW, "pull": best, "cosine": side})
            values[side] = read(out / f"val_round_{side}.json")["metrics"]["all"]["Overall_Score"]
        cosine = max(values, key=values.get)
        points["round"] = np.load(out / "points" / f"round_{cosine}.npy")
    else:
        print("The second search finds no more correct photos than one search with 70, so nothing is scored", flush=True)
    report = choose(points, first, cfg) | {"pull": best, "cosine": cosine, "recall": found, "checks": checks,
                                           "second_search": dict(first=FIRST, new=NEW, top=TOP, min_p=MIN_P, pulls=PULLS)}
    save(out / LOCK, report)
    print("LOCKED", json.dumps(report, indent=1), flush=True)


def open_pinpoint(folders: dict[str, Path], images: Path, *, cached_queries: np.ndarray | None = None) -> tuple[Any, list[Any], np.ndarray, float]:
    """The fixed 1,000 queries: photos and vectors, the V2-D lists of 100 photos, the V2-D query vectors and the share of pairs with a stored V12-D score.

    The photo vectors come from the V2-D run, so the gallery is not encoded again. No label is read."""
    import torch

    from embed_lora import Validation
    from embed_lora_pinpoint import unpack

    cfg, store = settings(), folders["v2d"] / pair.VECTORS
    ids = read(store / "ids.json")
    rows = {r["query_id"]: r for r in pair.release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")}
    rows = [rows[q] for q in ids["queries"]]
    records = [pair.text_record(r, {i: str(images / f"{i}.jpg") for i in r["reference_ids"]}, plain=True) for r in rows]
    names = pair.reference_names(records)
    if len(rows) != pair.SAMPLE or [Path(p).stem for p in names] != ids["references"]:
        raise ValueError("The stored vectors belong to other queries")
    vectors = {name: np.load(store / f"{name}.npy").astype(np.float32) for name in ("gallery", "references")}
    if any(len(vectors[name]) != len(ids[name]) for name in vectors):
        raise ValueError("Incomplete stored vectors")
    unpack(folders["mirror"] / "images", set(ids["references"]), images)
    if cached_queries is None:
        name, strength = pair.ADAPTER.split("@")
        asked = [(r.reference_paths, row["modification_text"]) for r, row in zip(records, rows, strict=True)]
        moved = pair.lora_queries(folders, folders["v2d"] / "lora", name, [float(strength)], asked)[pair.ADAPTER]
    else:
        moved = cached_queries
    references = dict(zip(names, torch.as_tensor(vectors["references"], device=pair.DEVICE), strict=True))
    view = pair.Gallery(ids["gallery"], [str(images / f"{i}.jpg") for i in ids["gallery"]], torch.as_tensor(vectors["gallery"], device=pair.DEVICE),
                        references, records)
    first = Validation.search(view, moved, ONE["top100"])
    view.p_yes = (pair.read_scores(folders["v12d"] / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl")
                  | pair.read_scores(folders["pair"] / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl"))
    overlap = float(np.mean([sum((r.query_id, i) in view.p_yes for i in r.candidate_ids) / len(r.candidate_ids) for r in first]))
    print(f"Overlap with the lists that V12-D scored: {overlap:.4f}", flush=True)
    if overlap < cfg["min_overlap"]:
        raise RuntimeError("The stored vectors do not reproduce the PinPoint lists")
    return view, first, moved, overlap


def pinpoint(folders: dict[str, Path], scratch: Path, out: Path, deadline: float, second: bool = False) -> None:
    """Report only. `second` ranks the second search too when validation rejected it."""
    if not (out / LOCK).is_file() or read(out / LOCK).get("locked") is not True:
        print("PinPoint skipped: nothing is locked", flush=True)
        return
    if read(out / LOCK)["chosen"] == "top100" and not second:
        print("PinPoint skipped: 100 photos stay, and their 1,000 queries are already ranked", flush=True)
        return
    from embed_lora_pinpoint import unpack

    locked, cfg = read(out / LOCK), settings()
    folder, images = out / "pinpoint_DO_NOT_SUBMIT", scratch / "pinpoint_photos"
    folder.mkdir(parents=True, exist_ok=True)
    view, first, moved, overlap = open_pinpoint(folders, images)
    unpack(folders["mirror"] / "images", {i for r in first for i in r.candidate_ids}, images)
    reranker = pair.open_v12d(folders, scratch, folder)
    gap = pair.check_scorer(reranker, first, view.p_yes, cfg["max_score_gap"])
    report: Row = dict(purpose="Report of a list locked on validation. Nothing is chosen from these rankings", locked=locked, overlap=round(overlap, 4),
                       mean_gap=gap, labels_read=False, fallback_mode=False, valid_for_submission=False, runs={})

    def rank(key: str, chosen: list[Any]) -> bool:
        file = folder / f"sample1000_{key}.jsonl"
        with file.open("w", encoding="utf-8") as stream, (folder / "p_yes_pinpoint.jsonl").open("a", encoding="utf-8") as log:
            done, new = run_queries(view, chosen, None, key, None, reranker, cfg, stream, log, deadline)
        report["runs"][key] = dict(complete=done == len(first), queries=done, new_pairs=new, file=file.name, sha256=sha(file))
        save(folder / "run.json", report)
        return done == len(first)

    if not all(rank(name, shorten(first, depth)) for name, depth in ONE.items()) or not (second or locked["chosen"] == "round"):   # their scores are stored
        return
    records = pulled(view, first, moved, locked["pull"])[locked["cosine"]]
    unpack(folders["mirror"] / "images", {i for r in records for i in r.candidate_ids}, images)
    rank("round", records)


def precheck(folders: dict[str, Path], pack: Path, expected: str, files: dict[str, dict[str, str]], out: Path) -> None:
    pair.precheck(folders, pack, expected, files, out)
    locked = read(folders["pair"] / LOCK)
    if (locked["chosen"], locked["adapter"], locked["reranker"]) != ("lora", pair.ADAPTER, "v12d"):
        raise ValueError("The earlier run locked another pair")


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
    elif stage == "encode":
        encode(folders, *pack, scratch, out)
        store = out / "val_vectors"   # 62,434 photos take 12 minutes, so a later run can read these
        store.mkdir(exist_ok=True)
        for name in ("gallery", "references"):
            np.save(store / f"{name}.npy", np.load(scratch / "vectors" / f"{name}.npy").astype(np.float16))
    elif stage == "compare":
        compare(folders, *pack, scratch, out, until)
    elif stage == "pinpoint":
        pinpoint(folders, scratch, out, until)
    elif stage == "report":
        save(out / LOCK, read(folders["rounds"] / LOCK))
        pinpoint(folders, scratch, out, until, second=True)
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
