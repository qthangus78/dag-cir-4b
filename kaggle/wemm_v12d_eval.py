"""WeMM query LoRA V2-D together with the reranker V12-D. Nothing is trained. Each step runs in its own process.

precheck: files of both finished runs, and every photo of the later steps
encode:   the original WeMM reads the validation photos again (wemm_lora_eval.encode)
compare:  V12-D scores the 100 photos of the original WeMM and of V2-D on the 1,403 validation queries, then one pair is locked
pinpoint: only after lock.json exists. Both pairs rank the fixed 1,000 queries. No PinPoint label is read (DR-02)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from lora_data import CONFIGS, Row, read, save, sha
from v11_eval import load_reranker, text_record
from wemm_lora_eval import LOCK, Bench, Gallery, encode, lora_queries, open_val, open_view, recall, reference_names, release_queries, run_queries
from wemm_lora_plan import decide, settings, total_parameters

Scores = dict[tuple[str, str], float]
ADAPTER = "keep_1@0.5"          # locked on validation by the V2-D run
MIN_COSINE = 0.999              # the LoRA must give the query vectors that its own run stored
VECTORS = "pinpoint_vectors_EVAL_ONLY"
V12D_OVERALL, MAX_CHANGE = 0.558447, 0.003   # original WeMM with V12-D, measured by the V12-D run on the same queries
DEVICE, SAMPLE = "cuda", 1000


def read_scores(path: Path) -> Scores:
    with path.open(encoding="utf-8") as stream:
        return {(q, i): p for q, i, p in map(json.loads, stream)}


def check_files(root: Path, files: dict[str, str]) -> None:
    changed = [name for name, digest in files.items() if sha(root / name) != digest]
    if changed:
        raise ValueError(f"Changed files in {root.name}: {changed}")


def open_v12d(folders: dict[str, Path], scratch: Path, out: Path) -> Any:
    """The scorer of the V12-D run. Its text names photos in plain words, never [REFn]."""
    import yaml

    from embed_lora import Reranker

    summary = read(folders["v12d"] / "summary.json")
    model = load_reranker(folders["v12d"] / "epoch_1", (summary["adapter_sha256"], summary["config_sha256"]))
    out.mkdir(parents=True, exist_ok=True)
    return Reranker(SimpleNamespace(reranker=model), yaml.safe_load((CONFIGS / "wemm_v10.yaml").read_bytes())["scorer"], scratch / "vision", out)


def check_scorer(reranker: Any, records: list[Any], known: Scores, limit: float) -> float:
    """Score some stored pairs again. Another adapter, sentence or photo shows here."""
    trial = [(r, rows) for r in records[::max(1, len(records) // 40)]
             if (rows := [n for n, i in enumerate(r.candidate_ids) if (r.query_id, i) in known][::10])]
    gaps = [abs(p - known[key]) for key, p in reranker.score(trial).items()]
    if not gaps or np.mean(gaps) > limit:
        raise RuntimeError(f"V12-D does not reproduce its stored scores: {len(gaps)} pairs, mean gap {np.mean(gaps) if gaps else None}")
    print(f"V12-D check on {len(gaps)} stored pairs: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
    return float(np.mean(gaps))


def check_vectors(new: np.ndarray, stored: np.ndarray, name: str) -> float:
    """Mean cosine with the vectors that the V2-D run stored for the same queries."""
    old = stored.astype(np.float32)
    if old.shape != new.shape:
        raise ValueError(f"Other {name} vectors: {old.shape}, {new.shape}")
    cosine = float(np.mean((new * old).sum(1) / np.linalg.norm(old, axis=1) / np.linalg.norm(new, axis=1)))
    print(f"{name}: mean cosine with the stored vectors {cosine:.6f}", flush=True)
    if cosine < MIN_COSINE:
        raise RuntimeError(f"{name} vectors differ from the V2-D run")
    return cosine


def choose(points: dict[str, np.ndarray], records: list[Any], cfg: Row) -> Row:
    """V2-D joins V12-D only when the lower 95% bound of its gain over the original WeMM with V12-D is above 0."""
    from wemm_trial import cluster

    if set(points) != {"base", "lora"} or any(v.shape != (len(records), 2) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete validation. Refusing to lock a partial comparison.")
    report = decide(points, [cluster(r) for r in records], cfg)
    return report | {"locked": True, "queries": len(records), "reranker": "v12d", "adapter": ADAPTER, "valid_for_submission": False,
                     "parameters": total_parameters(report["chosen"], cfg)}


def compare(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path, deadline: float) -> None:
    cfg, run = settings(), folders["v2d"]
    data, tagged = open_val(pack, expected, folders, scratch)
    # V12-D learned and scored sentences without [REFn], so its records are built that way for scoring and for the fusion.
    refs = {q.query_id: dict(zip(q.reference_ids, q.reference_paths, strict=True)) for q in data.queries}
    stored = {q.query_id: text_record(dict(query_id=q.query_id, reference_ids=q.reference_ids, modification_text=q.modification_text),
                                      refs[q.query_id], plain=True) for q in data.queries}
    if stored.keys() != tagged.keys():
        raise ValueError("Other validation queries")
    asked = [(q.reference_paths, q.modification_text) for q in data.queries]
    name, strength = ADAPTER.split("@")
    base = np.load(scratch / "vectors/queries.npy")
    moved = lora_queries(folders, run / "lora", name, [float(strength)], asked)[ADAPTER]
    checks = {"cosine_base": check_vectors(base, np.load(run / "val_queries_base.npy"), "Original queries"),
              "cosine_lora": check_vectors(moved, np.load(run / "val_queries_lora.npy"), "V2-D queries")}
    view = open_view(data, stored, scratch / "vectors")
    lists = {"base": view.search(base, cfg["depth"]), "lora": view.search(moved, cfg["depth"])}
    view.p_yes = read_scores(folders["v12d"] / "p_yes_v12d.jsonl")
    reranker = open_v12d(folders, scratch, out / "scores_v12d")
    checks["mean_gap"] = check_scorer(reranker, lists["base"], view.p_yes, cfg["max_score_gap"])
    bench = Bench(view, reranker, out, deadline)
    for key, records in lists.items():
        if not bench.score(key, records):
            print("Validation incomplete: nothing is locked", flush=True)
            return
        bench.finish(key, records, {"reranker": "v12d", "adapter": ADAPTER if key == "lora" else None})
        measured = read(out / f"val_{key}.json")["metrics"]["all"]["Overall_Score"]
        if key == "base" and abs(measured - V12D_OVERALL) > MAX_CHANGE:
            raise RuntimeError(f"The original WeMM with V12-D gives {measured}, not {V12D_OVERALL}")
    report = choose({key: np.load(out / "points" / f"{key}.npy") for key in lists}, lists["base"], cfg) | {"checks": checks}
    save(out / LOCK, report)
    print("LOCKED", json.dumps(report, indent=1), flush=True)


def pinpoint(folders: dict[str, Path], scratch: Path, out: Path, deadline: float) -> None:
    """Report only. The photo vectors come from the V2-D run, so the gallery is not encoded again."""
    if not (out / LOCK).is_file() or read(out / LOCK).get("locked") is not True:
        print("PinPoint skipped: nothing is locked", flush=True)
        return
    import torch

    from embed_lora import Validation
    from embed_lora_pinpoint import unpack

    locked, cfg, store = read(out / LOCK), settings(), folders["v2d"] / VECTORS
    folder, images, ids = out / "pinpoint_DO_NOT_SUBMIT", scratch / "pinpoint_photos", read(store / "ids.json")
    folder.mkdir(parents=True, exist_ok=True)
    rows = {r["query_id"]: r for r in release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")}
    rows = [rows[q] for q in ids["queries"]]
    paths = {i: str(images / f"{i}.jpg") for r in rows for i in r["reference_ids"]}
    records = [text_record(r, paths, plain=True) for r in rows]
    names = reference_names(records)
    if len(rows) != SAMPLE or [Path(p).stem for p in names] != ids["references"]:
        raise ValueError("The stored vectors belong to other queries")
    vectors = {name: np.load(store / f"{name}.npy").astype(np.float32) for name in ("gallery", "queries", "references")}
    if any(len(vectors[name]) != len(ids[name]) for name in vectors):
        raise ValueError("Incomplete stored vectors")
    unpack(folders["mirror"] / "images", set(ids["references"]), images)
    name, strength = ADAPTER.split("@")
    asked = [(r.reference_paths, row["modification_text"]) for r, row in zip(records, rows, strict=True)]
    moved = lora_queries(folders, folders["v2d"] / "lora", name, [float(strength)], asked)[ADAPTER]
    references = dict(zip(names, torch.as_tensor(vectors["references"], device=DEVICE), strict=True))
    view = Gallery(ids["gallery"], [str(images / f"{i}.jpg") for i in ids["gallery"]], torch.as_tensor(vectors["gallery"], device=DEVICE), references, records)
    sides = {"base": (vectors["queries"], Validation.search(view, vectors["queries"], cfg["depth"])),
             "lora": (moved, Validation.search(view, moved, cfg["depth"]))}
    view.p_yes = read_scores(folders["v12d"] / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl")
    overlap = float(np.mean([sum((r.query_id, i) in view.p_yes for i in r.candidate_ids) / cfg["depth"] for r in sides["base"][1]]))
    print(f"Overlap with the lists that V12-D scored: {overlap:.4f}", flush=True)
    if overlap < cfg["min_overlap"]:
        raise RuntimeError("The stored vectors do not reproduce the PinPoint lists")
    unpack(folders["mirror"] / "images", {i for _, lists in sides.values() for r in lists for i in r.candidate_ids}, images)
    reranker = open_v12d(folders, scratch, folder)
    gap = check_scorer(reranker, sides["base"][1], view.p_yes, cfg["max_score_gap"])
    report: Row = dict(purpose="Report of a pair locked on validation. Nothing is chosen from these rankings", locked=locked, overlap=round(overlap, 4),
                       mean_gap=gap, labels_read=False, fallback_mode=False, valid_for_submission=False, runs={})
    for key in dict.fromkeys((locked["chosen"], "base", "lora")):
        queries, lists = sides[key]
        file = folder / f"sample1000_{key}.jsonl"
        with file.open("w", encoding="utf-8") as stream, (folder / "p_yes_pinpoint.jsonl").open("a", encoding="utf-8") as log:
            done, new = run_queries(view, lists, queries, key, None, reranker, cfg, stream, log, deadline)
        report["runs"][key] = dict(complete=done == len(rows), queries=done, new_pairs=new, file=file.name, sha256=sha(file))
        save(folder / "run.json", report)


def precheck(folders: dict[str, Path], pack: Path, expected: str, files: dict[str, dict[str, str]], out: Path) -> None:
    from v11_eval import precheck as photos

    for root, digests in files.items():
        check_files(folders[root], digests)
    photos(folders, pack, expected, out)
    locked = read(folders["v2d"] / LOCK)
    if (locked["chosen"], locked["adapter"]) != ("lora", ADAPTER):
        raise ValueError(f"The V2-D run locked another setting: {locked['chosen']}, {locked.get('adapter')}")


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
    elif stage == "compare":
        compare(folders, *pack, scratch, out, until)
    elif stage == "pinpoint":
        pinpoint(folders, scratch, out, until)
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
