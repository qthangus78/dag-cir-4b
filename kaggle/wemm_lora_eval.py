"""Validation, decision and PinPoint steps of the WeMM query LoRA. Each one runs in its own process.

encode:   the original WeMM reads the 1,403 validation queries and 62,434 photos
rerank:   V10 scores the first 100 photos, then the same number with a second search round
compare:  the same two settings with the trained LoRA
lock:     one setting is chosen from the validation scores and written to lock.json
wording:  report only. Four input layouts for the queries with several photos, first search only
pinpoint: only after lock.json exists. Every measured setting ranks the fixed 1,000 queries for the report, then the locked
          setting ranks all 7,635. No PinPoint label is read here and nothing is chosen from these rankings (DR-02)
"""

from __future__ import annotations

from collections import defaultdict
import gc
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from lora_data import CONFIGS, Row, read, save, sha
from lora_v11_train import unpack_photos
from query_update import second_round
from v11_eval import load_reranker, open_pack, text_record, val_folder
from embed_lora_plan import paired_gain
from wemm_lora_plan import LAYOUTS, PLAIN, TRAINED, decide, layout_chat, settings, shared, total_parameters, use_layout
from wemm_lora_v2b import VARIANTS

POINTS, LOCK = "points", "lock.json"


def recall(view: Any, records: list[Any]) -> dict[str, float]:
    """Share of the correct photos that V10 gets to score, per group."""
    share = np.array([len(set(r.candidate_ids) & (good := view.labels[r.query_id].positive_ids)) / len(good) for r in records])
    return {name: round(float(share[rows].mean()), 6) for name, rows in view.groups.items()}


def open_val(pack: Path, expected: str, folders: dict[str, Path], scratch: Path) -> tuple[Any, dict[str, Any]]:
    """Validation set with the photos unpacked once for every later step."""
    val = open_pack(pack, expected)["val"]
    marker = scratch / "val_paths.json"
    if marker.is_file():
        paths = read(marker)
    else:
        paths = unpack_photos(val["files"], folders, scratch / "val_photos")
        save(marker, paths)
    data = val_folder(val, paths, scratch / "val")
    return data, {q["query_id"]: text_record(q, paths, plain=False) for q in val["queries"]}


def reference_names(queries: list[Any]) -> list[str]:
    return list(dict.fromkeys(p for q in queries for p in q.reference_paths))


def open_view(data: Any, stored: dict[str, Any], folder: Path, device: str = "cuda") -> Any:
    import torch

    from embed_lora import Validation

    view = Validation(data, stored, shared()["fusion"])
    view.gallery = torch.as_tensor(np.load(folder / "gallery.npy"), device=device)
    vectors = torch.as_tensor(np.load(folder / "references.npy"), device=device)
    view.references = dict(zip(reference_names(data.queries), vectors, strict=True))
    return view


def encode(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path) -> None:
    from embed_lora import encode_all
    from src.models.backbones import l2_normalize
    from wemm_lora_train import load_wemm

    data, _ = open_val(pack, expected, folders, scratch)
    backbone, _ = load_wemm(folders["wemm"])
    batch, folder = settings()["embed_batch"], scratch / "vectors"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = {"queries": (backbone.encode_queries, [(q.reference_paths, q.modification_text) for q in data.queries]),
            "references": (backbone.encode_images, reference_names(data.queries)),
            "gallery": (backbone.encode_images, [c.image_path for c in data.corpus])}
    for name, (encoder, values) in jobs.items():
        np.save(folder / f"{name}.npy", l2_normalize(encode_all(f"Validation {name}", encoder, values, batch)))
    np.save(out / "val_queries_base.npy", np.load(folder / "queries.npy").astype(np.float16))


def open_reranker(folders: dict[str, Path], scratch: Path, out: Path) -> Any:
    import yaml

    from embed_lora import Reranker

    adapter = shared()["reranker"]["adapter"]
    model = load_reranker(folders["v10"], (adapter["sha256"], adapter["config_sha256"]))
    scorer = yaml.safe_load((CONFIGS / "wemm_v10.yaml").read_bytes())["scorer"]
    out.mkdir(parents=True, exist_ok=True)
    return Reranker(SimpleNamespace(reranker=model), scorer, scratch / "vision", out)


class Bench:
    """Scores settings one by one. Every finished setting is stored at once, so a stopped run keeps what it has."""

    def __init__(self, view: Any, reranker: Any, out: Path, deadline: float) -> None:
        self.view, self.reranker, self.out, self.deadline, self.cfg = view, reranker, out, deadline, settings()

    def score(self, name: str, records: list[Any]) -> bool:
        return self.reranker.fill(name, self.view, records, self.cfg["depth"], self.deadline)

    def finish(self, name: str, records: list[Any], extra: Row | None = None) -> None:
        rankings = self.view.fuse(records, self.cfg["depth"])
        metrics, points = self.view.measure(rankings)
        scored = recall(self.view, records)
        (self.out / POINTS).mkdir(parents=True, exist_ok=True)
        np.save(self.out / POINTS / f"{name}.npy", points)
        save(self.out / f"ranking_{name}.json", {r.query_id: ids for r, ids in zip(records, rankings, strict=True)})
        save(self.out / f"val_{name}.json", {"metrics": metrics, "recall_of_scored": scored, **(extra or {})})
        print(f"== {name}", metrics["all"], "recall of the scored photos", scored["all"], extra or "", flush=True)

    def update(self, name: str, records: list[Any], vectors: Any, option: Row | None, source: str | None) -> tuple[Row, str] | None:
        """Second round. Without a given option, choose it by recall, which needs no further score."""
        cfg = self.cfg
        options = [option] if option else cfg["update"]["options"]
        rounds = [second_round(self.view, records, vectors, o, cfg, cfg["depth"]) for o in options]
        found = [recall(self.view, original)["all"] for original, _ in rounds]
        best = int(np.argmax(found))
        original, refined = rounds[best]
        if not self.score(name, original):
            return None
        sides = {"original": original, "refined": refined}
        report: Row = {"option": options[best], "recall_by_option": [[o, r] for o, r in zip(options, found, strict=True)]}
        if source is None:   # which cosine the score fusion should read
            values = {k: float(self.view.measure(self.view.fuse(v, cfg["depth"]))[0]["all"]["Overall_Score"]) for k, v in sides.items()}
            source = max(values, key=values.get)
            report["overall_by_cosine"] = values
        self.finish(name, sides[source], report | {"cosine": source})
        return options[best], source


def rerank(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path, deadline: float) -> None:
    import torch

    cfg = settings()
    data, stored = open_val(pack, expected, folders, scratch)
    view = open_view(data, stored, scratch / "vectors")
    queries = np.load(scratch / "vectors/queries.npy")
    records = view.search(queries, cfg["depth"])
    with (out / "val_wemm_top100.jsonl").open("w", encoding="utf-8") as stream:
        for r in records:
            row = json.loads(r.to_json())
            row.pop("reference_paths"), row.pop("candidate_paths")
            stream.write(json.dumps(row) + "\n")
    print("WeMM Stage 1", view.measure([r.candidate_ids for r in records])[0]["all"], recall(view, records), flush=True)
    reranker = open_reranker(folders, scratch, out / "scores")
    view.p_yes = known_scores(out)   # scores of an earlier run with the same V10, photos and sentences
    if view.p_yes:
        trial = [(r, rows) for r in records[::max(1, len(records) // 40)] if (rows := [n for n, i in enumerate(r.candidate_ids) if (r.query_id, i) in view.p_yes][::10])]
        gaps = [abs(p - view.p_yes[key]) for key, p in reranker.score(trial).items()]
        print(f"V10 check on {len(gaps)} stored validation pairs: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
        if np.mean(gaps) > cfg["max_score_gap"]:
            raise RuntimeError("V10 does not reproduce its stored validation scores")
    bench = Bench(view, reranker, out, deadline)
    if not bench.score("WeMM top 100", records):
        return
    bench.finish("base", records)
    chosen = bench.update("update", records, torch.as_tensor(queries), None, None)
    if chosen:
        save(out / "update.json", {"option": chosen[0], "cosine": chosen[1]})


def known_scores(out: Path) -> dict[tuple[str, str], float]:
    return {(q, i): p for path in sorted(out.glob("scores*/p_yes_new.jsonl"))
            for q, i, p in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def lora_queries(folders: dict[str, Path], trained: Path, name: str, strengths: list[float], asked: list[Any]) -> dict[str, np.ndarray]:
    """Query vectors of the trained adapters. An empty `name` encodes all of them."""
    import torch

    from embed_lora import encode_all, load_adapter, set_strength
    from src.models.backbones import l2_normalize
    from wemm_lora_train import attach, load_wemm

    cfg, summary = settings(), read(trained / "summary.json")
    backbone, _ = load_wemm(folders["wemm"])
    use_layout(backbone, summary.get("layout", "A"), cfg["wording_test"]["instruction"])   # the layout of its training
    model, _ = attach(backbone.torch_module, cfg["lora"])
    found = {}
    for adapter in [name] if name else summary["adapters"]:
        load_adapter(model, trained / adapter, summary["adapters"][adapter])
        for strength in strengths:
            set_strength(model, strength, cfg["lora"])
            found[f"{adapter}@{strength:g}"] = l2_normalize(
                encode_all(f"Queries, {adapter} at {strength:g}", backbone.encode_queries, asked, cfg["embed_batch"]))
    del model, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return found


def compare(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float) -> None:
    import torch

    cfg = settings()
    summary = read(trained / "summary.json") if (trained / "summary.json").is_file() else {"status": "missing", "adapters": {}}
    status = summary["status"]   # still "running" when training broke after an epoch: that epoch is worth measuring
    variant = summary.get("variant")
    if variant in VARIANTS and status != "complete":
        raise ValueError(f"{variant} cannot evaluate an unfinished or failed run: {status}")
    if not summary["adapters"] or status == "kl_failed" or not (out / "val_base.json").is_file():
        print("LoRA not compared. Training:", status, "Base scored:", (out / "val_base.json").is_file(), flush=True)
        return
    data, stored = open_val(pack, expected, folders, scratch)
    asked = [(q.reference_paths, q.modification_text) for q in data.queries]
    found = lora_queries(folders, trained, "", cfg["lora"]["strengths"], asked)
    view = open_view(data, stored, scratch / "vectors")
    lists = {name: view.search(vectors, cfg["depth"]) for name, vectors in found.items()}
    records = next(iter(lists.values()))
    recalls = {name: recall(view, records) for name, records in lists.items()}
    best = max(recalls, key=lambda name: recalls[name]["all"])
    view.p_yes = known_scores(out)
    bench = Bench(view, open_reranker(folders, scratch, out / "scores_lora"), out, deadline)
    tested: Row = {}
    if variant in ("v2c", "v2d"):   # V10 scores one adapter at every strength
        scores = {}

        def trial(names: list[str]) -> str | None:
            """V10 scores each setting. Returns the one with the highest Overall, or nothing when the time is over."""
            for name in names:
                if not bench.score(name, lists[name]):
                    return None
                metrics, points = view.measure(view.fuse(lists[name], cfg["depth"]))
                np.save(out / f"strength_{name.split('@')[1] if variant == 'v2c' else name}.npy", points)
                tested[name], scores[name] = metrics, points
                print(f"== {name}", metrics["all"], "recall", recalls[name]["all"], flush=True)
            return max(names, key=lambda name: float(tested[name]["all"]["Overall_Score"]))

        if variant == "v2c":
            best = trial([n for n in lists if n.startswith("final@")])
        else:   # first the keep weight at the default strength, then the other strength of that adapter
            from wemm_lora_v2b import settings as training_settings

            rule = training_settings(variant)["strength"]
            best = trial([n for n in lists if n.endswith(f"@{rule['default']:g}")])
            if best and not trial([f"{best.split('@')[0]}@{rule['other']:g}"]):
                return
        if not best:
            return
    choice: Row = {"chosen": best, "status": status, "recall": recalls, "after_v10": tested}
    if variant == "v2d":
        choice |= default_strength(scores, best.split("@")[0], records, cfg)
        best = choice["chosen"]
    save(out / "lora_choice.json", choice)
    print("LoRA Recall@100", {k: v["all"] for k, v in recalls.items()}, "chosen", best, flush=True)
    np.save(out / "val_queries_lora.npy", found[best].astype(np.float16))
    if not bench.score("LoRA top 100", lists[best]):
        return
    bench.finish("lora", lists[best], {"adapter": best})
    if (out / "update.json").is_file():   # the setting found without the LoRA, not tuned again
        update = read(out / "update.json")
        bench.update("lora_update", lists[best], torch.as_tensor(found[best]), update["option"], update["cosine"])


def default_strength(points: dict[str, np.ndarray], adapter: str, records: list[Any], cfg: Row) -> Row:
    """V2-D keeps its default strength unless the other one gains more than sampling noise on validation."""
    from wemm_lora_v2b import settings as training_settings
    from wemm_trial import cluster

    rule = training_settings("v2d")["strength"]
    default, other = (f"{adapter}@{rule[k]:g}" for k in ("default", "other"))
    gain = paired_gain(points[other], points[default], cfg["bootstrap"], cfg["seed"], [cluster(r) for r in records])
    return {"chosen": other if gain["low"] > 0 else default, "strength_test": {"default": default, "other": other, **gain}}


def lock(trained: Path, out: Path, variant: str = "v1") -> None:
    """V2-B and V2-C need every setting measured on every query. Only their own config file is in the notebook."""
    from wemm_trial import cluster

    points, full = {p.stem: np.load(p) for p in sorted((out / POINTS).glob("*.npy"))}, variant in VARIANTS
    if full:
        from wemm_lora_v2b import settings as training_settings

        size = training_settings(variant)["validation_queries"]
        if (set(points) != set(PLAIN + TRAINED)
                or any(v.shape != (size, 2) or not np.isfinite(v).all() or not (out / f"val_{name}.json").is_file()
                       for name, v in points.items())):
            raise ValueError("Incomplete validation. Refusing to lock a partial comparison.")
    if "base" not in points:
        print("Nothing to lock: the original WeMM has no validation score", flush=True)
        return
    rows = [json.loads(line) for line in (out / "val_wemm_top100.jsonl").read_text(encoding="utf-8").splitlines()]
    if full and (len(rows) != size or len({r["query_id"] for r in rows}) != size):
        raise ValueError("Incomplete validation query list")
    report = decide(points, [cluster(SimpleNamespace(**r)) for r in rows], settings())
    chosen = report["chosen"]
    report |= {"locked": True, "queries": len(rows), "valid_for_submission": False,
               "parameters": total_parameters(chosen, settings()), "measured": [n for n in (*PLAIN, *TRAINED) if n in points]}
    if any(n.endswith("update") for n in points):
        report["update"] = read(out / "update.json")
    if any(n in TRAINED for n in points):
        report["adapter"] = read(out / "lora_choice.json")["chosen"]
        report["adapter_sha256"] = read(trained / "summary.json")["adapters"][report["adapter"].split("@")[0]]
    save(out / LOCK, report)
    print("LOCKED", json.dumps(report, indent=1), flush=True)


def wording(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path) -> None:
    """Compare the four layouts on validation with the original WeMM and with the chosen LoRA. No V10 score is added."""
    from embed_lora import load_adapter, set_strength
    from src.models.backbones import l2_normalize
    from wemm_lora_train import attach, load_wemm
    from wemm_trial import cluster

    cfg = settings()
    rules = cfg["wording_test"]
    data, stored = open_val(pack, expected, folders, scratch)
    view = open_view(data, stored, scratch / "vectors")
    rows = [n for n, q in enumerate(data.queries) if len(q.reference_paths) > 1]
    asked = [data.queries[n] for n in rows]
    clusters = [cluster(q) for q in asked]
    backbone, _ = load_wemm(folders["wemm"])
    chats = {name: [layout_chat(backbone._messages, q.reference_paths, q.modification_text, backbone.instruction, name, rules["instruction"]) for q in asked] for name in LAYOUTS}
    report: Row = dict(purpose="Report only. It is written after the lock and changes no setting", queries=len(rows),
                       instruction=rules["instruction"], stage="first search, before V10", models={})

    def measure(model: str, vectors: np.ndarray, usual: str = "A") -> None:
        """Queries with one photo keep their stored vector, so only the layout differs."""
        values, points = {}, {}
        for name in LAYOUTS:
            new = l2_normalize(backbone._encode(chats[name], cfg["embed_batch"]))
            if name == usual and (same := float((new * vectors[rows]).sum(axis=1).min())) < rules["min_cosine"]:
                raise RuntimeError(f"Layout {usual} does not reproduce the stored {model} vectors: {same:.4f}")
            full = vectors.copy()
            full[rows] = new
            records = view.search(full, cfg["depth"])
            metrics, scores = view.measure([r.candidate_ids for r in records])
            points[name] = scores[rows]
            found = np.array([len(set(records[n].candidate_ids) & (good := view.labels[records[n].query_id].positive_ids)) / len(good) for n in rows])
            values[name] = {"all_queries": metrics["all"], "several_photos": metrics[f"refs_{len(asked[0].reference_paths)}"],
                            f"Recall@{cfg['depth']}": round(float(found.mean()), 6)}
            if name != "A":
                values[name]["gain_over_A"] = paired_gain(points[name], points["A"], cfg["bootstrap"], cfg["seed"], clusters)
            np.save(out / f"wording_{model}_{name}.npy", new.astype(np.float16))
            save(out / f"wording_{model}_{name}.json", {records[n].query_id: records[n].candidate_ids for n in rows})
            print(f"== wording {model} {name}", values[name], flush=True)
        report["models"][model] = {"usual_layout": usual, "cosine_with_stored": round(same, 6), "layouts": values}
        save(out / "wording.json", report)

    measure("base", np.load(scratch / "vectors/queries.npy"))
    if (out / "lora_choice.json").is_file() and (out / "val_queries_lora.npy").is_file():
        chosen = read(out / "lora_choice.json")["chosen"]
        adapter, strength = chosen.split("@")
        model, _ = attach(backbone.torch_module, cfg["lora"])
        load_adapter(model, trained / adapter, read(trained / "summary.json")["adapters"][adapter])
        set_strength(model, float(strength), cfg["lora"])
        measure("lora", l2_normalize(np.load(out / "val_queries_lora.npy").astype(np.float32)), read(trained / "summary.json").get("layout", "A"))


def release_queries(parquet: Path) -> list[Row]:
    """Query columns of the release only. The label columns are not read."""
    import pyarrow.parquet as pq

    from src.data.pinpoint_dataset import _signature

    names = ["query_id", "query_image_signature", "query_image_signature2", "instruction"]
    seen: dict[str, int] = defaultdict(int)
    rows = []
    for row in pq.read_table(parquet, columns=names).to_pylist():
        name = str(row["query_id"])
        refs = [s for s in map(_signature, (row[names[1]], row[names[2]])) if s is not None]
        rows.append(dict(query_id=f"{name}_p{seen[name]}" if seen[name] else name, reference_ids=refs,
                         modification_text=str(row["instruction"] or "")))
        seen[name] += 1
    return rows


class Gallery:
    """What the search and the second round need from PinPoint. It holds no label."""

    def __init__(self, ids: list[str], paths: list[str], gallery: Any, references: dict[str, Any], records: list[Any]) -> None:
        self.ids, self.paths, self.place = ids, paths, {i: n for n, i in enumerate(ids)}
        self.gallery, self.references, self.p_yes = gallery, references, {}
        self.queries, self.stored = records, {r.query_id: r for r in records}   # a record has every field that search reads


def run_queries(view: Any, records: list[Any], queries: Any, name: str, update: Row | None, reranker: Any, cfg: Row, stream: Any, log: Any,
                deadline: float) -> tuple[int, int]:
    """Score and rank eight queries at a time. Only finished queries are written. Returns their number and the new pairs."""
    from src.pipeline.stages import fuse_record

    fusion, new, done, started = shared()["fusion"], 0, 0, time.monotonic()

    def fill(part: list[Any], depth: int) -> int:
        jobs = [(r, rows) for r in part if (rows := [n for n, i in enumerate(r.candidate_ids[:depth]) if (r.query_id, i) not in view.p_yes])]
        if jobs:
            found = reranker.score(jobs)
            view.p_yes.update(found)
            log.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items())
            log.flush()
        return sum(len(rows) for _, rows in jobs)

    for at in range(0, len(records), 8):
        if time.monotonic() > deadline:
            break
        part = records[at:at + 8]
        if name.endswith("update"):
            new += fill(part, cfg["first"])
            sides = second_round(view, part, queries[at:at + 8], update["option"], cfg, cfg["depth"])
            part = sides[0 if update["cosine"] == "original" else 1]
        new += fill(part, cfg["depth"])
        for r in part:
            ranked = fuse_record(r, {i: view.p_yes[r.query_id, i] for i in r.candidate_ids}, fusion, 50)
            stream.write(json.dumps({"query_id": r.query_id, "ranking": [c.image_id for c in ranked]}) + "\n")
        stream.flush()
        done += len(part)
        if at // 8 % 50 == 0:
            print(f"PinPoint {name}: {done}/{len(records)} queries, {new} new pairs in {time.monotonic() - started:.0f}s", flush=True)
    return done, new


def pinpoint(folders: dict[str, Path], lists: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float,
             sample_only: bool = False, adapter: str | None = None, known: tuple[Path, str] | None = None) -> None:
    """`adapter` reports another strength that V10 already measured on validation. The lock stays as it is.
    `known` holds V10 scores of an earlier PinPoint run, with their digest."""
    if not (out / LOCK).is_file() or read(out / LOCK).get("locked") is not True:
        print("PinPoint skipped: nothing is locked", flush=True)
        return
    locked, cfg = read(out / LOCK), settings()
    if sha(lists) != expected:
        raise ValueError("Changed PinPoint lists")
    if known and sha(known[0]) != known[1]:
        raise ValueError("Changed V10 scores of the earlier PinPoint run")
    if adapter and (not sample_only or adapter not in read(out / "lora_choice.json")["after_v10"]):
        raise ValueError("Only a strength measured on validation can be reported, and only on the fixed sample")
    import torch

    from embed_lora import Validation, encode_all
    from embed_lora_pinpoint import unpack
    from src.models.backbones import l2_normalize
    from wemm_lora_train import load_wemm

    folder, images = out / "pinpoint_DO_NOT_SUBMIT", scratch / "pinpoint_photos"
    folder.mkdir(parents=True, exist_ok=True)
    with lists.open("rb") as stream:
        old = dict(np.load(stream))
    ids, order = old["gallery_ids"].tolist(), {q: n for n, q in enumerate(old["query_ids"].tolist())}
    rows = release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")
    if {r["query_id"] for r in rows} != order.keys():
        raise ValueError("The stored lists hold other queries")
    sample = set(old["sample_ids"].tolist())
    if sample_only:
        rows = [r for r in rows if r["query_id"] in sample]
    unpack(folders["mirror"] / "images", {*ids, *(i for r in rows for i in r["reference_ids"])}, images)
    paths = {i: str(images / f"{i}.jpg") for r in rows for i in r["reference_ids"]}
    records = [text_record(r, paths, plain=False) for r in rows]
    asked = [(r.reference_paths, row["modification_text"]) for r, row in zip(records, rows, strict=True)]
    names, photos = reference_names(records), [str(images / f"{i}.jpg") for i in ids]
    backbone, _ = load_wemm(folders["wemm"])
    vectors = {name: l2_normalize(encode_all(f"PinPoint {name}", encoder, values, cfg["embed_batch"])) for name, encoder, values in (
        ("references", backbone.encode_images, names), ("queries", backbone.encode_queries, asked), ("gallery", backbone.encode_images, photos))}
    del backbone
    gc.collect()
    torch.cuda.empty_cache()
    store = out / "pinpoint_vectors_EVAL_ONLY"   # the original WeMM never changes, so a later report can read these
    store.mkdir(exist_ok=True)
    (store / ".cs419_eval_only").touch()
    for name, values in vectors.items():
        np.save(store / f"{name}.npy", values.astype(np.float16))
    save(store / "ids.json", {"references": [Path(p).stem for p in names], "queries": [r.query_id for r in records], "gallery": ids})
    references = dict(zip(names, torch.as_tensor(vectors["references"], device="cuda"), strict=True))
    view = Gallery(ids, photos, torch.as_tensor(vectors["gallery"], device="cuda"), references, records)
    found = Validation.search(view, vectors["queries"], cfg["depth"])
    overlap = float(np.mean([len({ids[k] for k in old["candidates"][order[r.query_id]]} & set(r.candidate_ids)) / cfg["depth"] for r in found]))
    print(f"Overlap with the stored WeMM lists: {overlap:.4f}", flush=True)
    if overlap < cfg["min_overlap"]:
        raise RuntimeError("WeMM does not reproduce its stored PinPoint lists")
    sides = {"base": (torch.as_tensor(vectors["queries"]), found)}
    used = adapter or locked.get("adapter")
    if used:
        folder_name, strength = used.split("@")
        moved = lora_queries(folders, trained, folder_name, [float(strength)], asked)[used]
        sides["lora"] = torch.as_tensor(moved), Validation.search(view, moved, cfg["depth"])
    for q, n in order.items():
        view.p_yes.update(((q, ids[k]), float(p)) for k, p in zip(old["candidates"][n], old["p_yes"][n], strict=True))
    if known:
        extra = {(q, i): p for q, i, p in map(json.loads, known[0].read_text(encoding="utf-8").splitlines())}
        view.p_yes = extra | view.p_yes   # the stored lists win
        print(f"Reused {len(extra)} V10 scores of the earlier PinPoint run", flush=True)

    reranker = open_reranker(folders, scratch, folder)
    trial = [(r, rows) for r in (*found[:3], *[r for r in found if r.is_multi_image][:2])
             if (rows := [n for n, i in enumerate(r.candidate_ids) if (r.query_id, i) in view.p_yes][:10])]
    gaps = [abs(p - view.p_yes[key]) for key, p in reranker.score(trial).items()]
    print(f"V10 check on {len(gaps)} pairs: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
    if np.mean(gaps) > cfg["max_score_gap"]:
        raise RuntimeError("V10 does not reproduce its stored PinPoint scores")
    report: Row = dict(purpose="Report of settings fixed on validation. Nothing is chosen from these rankings", locked=locked, overlap=round(overlap, 4),
                       labels_read=False, fallback_mode=False, valid_for_submission=False, runs={})
    if adapter:
        report |= {"purpose": "Report of another strength. The lock is unchanged and nothing is chosen from these rankings", "reported_adapter": adapter}

    def rank(name: str, label: str, rows: list[int]) -> None:
        queries, lists_ = sides["lora" if name in TRAINED else "base"]
        file = folder / f"{label}_{name}.jsonl"
        with file.open("w", encoding="utf-8") as stream, (folder / "p_yes_pinpoint.jsonl").open("a", encoding="utf-8") as log:
            done, new = run_queries(view, [lists_[n] for n in rows], queries[rows], name, locked.get("update"), reranker, cfg, stream, log, deadline)
        report["runs"][f"{label}_{name}"] = dict(complete=done == len(rows), queries=done, new_pairs=new, file=file.name, sha256=sha(file))
        save(folder / "run.json", report)
        print("PinPoint finished", label, name, done, "of", len(rows), flush=True)

    chosen = locked["chosen"]
    if adapter:
        for name in ("lora", "base"):
            rank(name, "sample1000", list(range(len(found))))
        return
    for name in dict.fromkeys((chosen, *locked["measured"])):   # the locked setting first
        rank(name, "sample1000", [n for n, r in enumerate(found) if r.query_id in sample])
    if chosen != "base" and not sample_only:   # the full run of the original WeMM + V10 already exists
        rank(chosen, "full", list(range(len(found))))


def precheck(folders: dict[str, Path], packs: dict[str, tuple[Path, str]], out: Path) -> None:
    """Hashes and photo archives of every later step, before the first GPU hour."""
    from v11_eval import precheck as photos, register_release

    photos(folders, *packs["eval"], out)
    for name in ("train", "lists", "texts"):
        if sha(packs[name][0]) != packs[name][1]:
            raise ValueError(f"Changed input: {name}")
    adapter = shared()["reranker"]["adapter"]
    if (sha(folders["v10"] / "adapter_model.safetensors"), sha(folders["v10"] / "adapter_config.json")) != (adapter["sha256"], adapter["config_sha256"]):
        raise ValueError("Unexpected V10 adapter")
    import pyarrow.parquet as pq

    with packs["lists"][0].open("rb") as stream:
        stored = set(np.load(stream)["query_ids"].tolist())
    release = folders["mirror"] / "pinpoint"
    if set(map(str, pq.read_table(release / "pinpoint_licensed.parquet", columns=["query_id"]).to_pydict()["query_id"])) != stored:
        raise ValueError("The PinPoint release holds other queries than the stored lists")
    register_release(release)


def main(stage: str, arguments: str) -> None:
    import torch

    a = json.loads(arguments)
    torch.set_num_threads(4)
    folders = {k: Path(v) for k, v in a["folders"].items()}
    scratch, out, trained = Path(a["scratch"]), Path(a["out"]), Path(a["trained"])
    for path in (scratch, out):
        path.mkdir(parents=True, exist_ok=True)
    packs = {k: (Path(path), digest) for k, (path, digest) in a["packs"].items()}
    until = {k: a["start"] + 60 * v for k, v in settings()["stop_minutes"].items()}
    if stage == "precheck":
        precheck(folders, packs, out)
    elif stage == "encode":
        encode(folders, *packs["eval"], scratch, out)
    elif stage == "rerank":
        rerank(folders, *packs["eval"], scratch, out, until["rerank"])
    elif stage == "compare":
        compare(folders, *packs["eval"], trained, scratch, out, until["compare"])
    elif stage == "lock":
        lock(trained, out, a.get("variant") or "v1")
    elif stage == "wording":
        wording(folders, *packs["eval"], trained, scratch, out)
    elif stage == "pinpoint":
        pinpoint(folders, *packs["lists"], trained, scratch, out, until["pinpoint"], a.get("sample_only", False),
                 a.get("adapter"), (Path(a["known"][0]), a["known"][1]) if a.get("known") else None)
    else:
        raise ValueError(stage)
