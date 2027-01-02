"""Select, rewrite and download extra MERIT and FashionIQ train queries for the Stage 1 embedder.

Every choice is a fixed rule with a seeded order, so a rerun gives the same queries.
``select`` drafts a rule sentence from ``src.data.query_rewrite``. ``gate`` replaces it with the offline sentence
from ``rewrites.json`` and drops the queries that have none. No model runs in this script.

    python scripts/prepare_embed_train.py select
    python scripts/prepare_embed_train.py images
    python scripts/prepare_embed_train.py gate
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Iterable

from PIL import Image, ImageOps, ImageStat
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.import_fashion_cir import CATEGORIES, ImageStore, image_urls, read_json, write_json
from scripts.import_merit_cir import cached_asset, download_assets, index as merit_index
from src.data.query_rewrite import (
    MERIT_NOUNS, FashionParts, MeritParts, fashion_faults, merit_faults, merit_text, parse_fashion, parse_merit,
    rewrite_fashion, rewrite_merit, _VAGUE,
)
from src.data.schemas import DatasetSplitGuard as Guard

SEED = "cs419-embed-train-v1"
DATA = ROOT / "data"
EXTERNAL = DATA / "external_cir"
SOURCES = EXTERNAL / "sources"
OUTPUT = EXTERNAL / "embed_v1"
VISUAL = DATA / "cir_split_1212_val"
PREVIOUS = (DATA / "cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train", EXTERNAL / "fashioniq_train_500_addition")
RULES = yaml.safe_load((ROOT / "configs/embed_train.yaml").read_bytes())
QUOTA = RULES["queries"]
CANDIDATES = {source: round(count * RULES["spare"][source]) for source, count in QUOTA.items()}
MIN_NEGATIVES, MAX_NEGATIVES = RULES["negatives"]["min_released"], RULES["negatives"]["max_per_query"]
IMAGE_FIELDS = ("reference_ids", "positive_ids", "hard_negative_ids")
MIX = {"MERIT": {"description": 25, "conversational": 25, "imperative": 25, "question": 20, "minimal": 5},
       "FashionIQ": {"description": 25, "conversational": 25, "imperative": 30, "question": 20}}


def seeded(*parts: object) -> bytes:
    return sha256(":".join(map(str, (SEED, *parts))).encode()).digest()


def shares(pools: dict[str, int], total: int) -> dict[str, int]:
    """Split a total evenly, and pass on what a small category cannot fill."""
    result = dict.fromkeys(pools, 0)
    while total and (open_ := sorted((k for k in pools if result[k] < pools[k]), key=lambda k: pools[k] - result[k])):
        step = max(total // len(open_), 1)
        for key in open_:
            extra = min(step, pools[key] - result[key], total)
            result[key] += extra
            total -= extra
    return result


def assign_styles(rows: list[dict], mix: dict[str, int]) -> None:
    """Spread the style mix over the rows of one source in a seeded order."""
    cycle = sorted((s for s, n in mix.items() for _ in range(n)))
    for position, row in enumerate(sorted(rows, key=lambda r: seeded("style", r["query_id"]))):
        row["style"] = cycle[(position * 37) % 100]


def held_out() -> tuple[set[str], set[str], set[str], set[str]]:
    """Return evaluation images, used query IDs, used FashionIQ pairs and used targets."""
    images = {row["image_id"] for row in read_json(VISUAL / "corpus_val.json")}
    visual = read_json(VISUAL / "queries_val.json")
    images.update(i for q in visual for i in q["reference_ids"])
    for path in (EXTERNAL / "merit/test_images.json", EXTERNAL / "merit_shoes/val_images.json"):
        images.update(f"merit:{i}" for i in read_json(path))
    images |= fashion_validation()
    previous = [q for folder in PREVIOUS for q in read_json(folder / "queries_train.json")] + visual
    pairs = {frozenset(q["pair_id"].split(":")[:2]) for q in previous if q["query_id"].startswith("fashioniq:")}
    targets = {i for q in previous for i in q.get("target_hard") or q["positive_ids"]}
    return images, {q["query_id"] for q in previous}, pairs, targets


def guard_images(name: str, image_ids: Iterable[str]) -> None:
    """Check IDs against the evaluation registry, with and without our source prefix."""
    ids = set(image_ids)
    Guard.assert_no_eval_overlap(name, ids)
    Guard.assert_no_eval_overlap(name, {i.split(":", 1)[-1] for i in ids})


def fashion_validation() -> set[str]:
    return {f"fashioniq:{i}" for c in CATEGORIES for i in read_json(SOURCES / f"fashioniq/image_splits/split.{c}.val.json")}


def concrete(detail: str) -> int:
    return len(set(re.findall(r"[a-z'-]+", detail)) - _VAGUE)


def pick_merit(evaluation: set[str], used: set[str], targets: set[str]) -> tuple[list[dict], dict]:
    audit: Counter = Counter()
    pools: dict[str, list[tuple[tuple, dict, MeritParts]]] = {}
    with (SOURCES / "merit/queries-train.json").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            audit["released"] += 1
            refs, pos = ([f"merit:{i}" for i in item[k]] for k in ("query", "pos_candidate"))
            neg = list(dict.fromkeys(f"merit:{i}" for i in item["hard_negative"]))
            query_id = f"merit:train:{item['idx']}"
            if len(neg) < MIN_NEGATIVES or len(pos) != 1:
                audit["too few hard negatives"] += 1
                continue
            if set(pos) & {*refs, *neg} or set(refs) & set(neg) or len(set(refs)) != len(refs):
                audit["inconsistent labels"] += 1
                continue
            if query_id in used or pos[0] in targets or {*refs, *pos, *neg} & evaluation:
                audit["used before or in evaluation"] += 1
                continue
            parts = parse_merit(item["query instruction"], len(refs))
            if parts is None:
                audit["vague, not visible or not parsed"] += 1
                continue
            category = "headphones" if parts.category == "headphone" else parts.category
            row = {"query_id": query_id, "source": "MERIT", "category": category, "reference_ids": refs, "positive_ids": pos,
                   "hard_negative_ids": sorted(neg, key=lambda i: seeded("negative", query_id, i))[:MAX_NEGATIVES],
                   "source_text": merit_text(item["query instruction"])}
            rank = (-min(concrete(parts.detail), 2), -min(len(neg), MAX_NEGATIVES), seeded("merit", query_id))
            pools.setdefault(category, []).append((rank, row, parts))

    ordered: dict[str, list[tuple[dict, MeritParts]]] = {}
    for category, pool in pools.items():
        limit = CANDIDATES["MERIT"]
        combos, details, seen, kept = Counter(), Counter(), Counter(), []
        for _, row, parts in sorted(pool, key=lambda entry: entry[0]):
            combo = tuple(sorted(parts.attributes))
            # Every target is new. A reference photo may serve a few queries, which keeps small categories alive.
            if (seen[row["positive_ids"][0]] or max(seen[i] for i in row["reference_ids"]) >= 3
                    or combos[combo] >= 40 or details[parts.detail] >= 2):
                continue
            combos[combo] += 1
            details[parts.detail] += 1
            seen.update((*row["reference_ids"], *row["positive_ids"]))
            kept.append((row, parts))
            if len(kept) == limit:
                break
        ordered[category] = kept
        audit[f"usable {category}"] = len(pool)
    quota = shares({k: len(v) for k, v in ordered.items()}, CANDIDATES["MERIT"])
    # The release repeats some ``idx`` values for unrelated queries. Keep the first one we picked.
    chosen, names = [], set()
    for category, pairs in ordered.items():
        for pair in pairs[:quota[category]]:
            if pair[0]["query_id"] in names:
                audit["repeated released ID"] += 1
                continue
            names.add(pair[0]["query_id"])
            chosen.append(pair)
    assign_styles([row for row, _ in chosen], MIX["MERIT"])
    for row, parts in chosen:
        row["text"] = rewrite_merit(parts, row["style"], row["query_id"])
        if faults := merit_faults(parts, row["text"]):
            raise ValueError(f"{row['query_id']}: {faults}")
    return [row for row, _ in chosen], dict(audit)


def fashion_score(parts: FashionParts) -> int:
    """Prefer several clear details. A bare 'with sleeves' or 'with straps' says little."""
    bare = sum(phrase in ("sleeves", "straps") for _, phrase in parts.details)
    return len(parts.families) + bool(parts.colors) - 2 * bare


def pick_fashion(evaluation: set[str], pairs: set[frozenset], targets: set[str]) -> tuple[list[dict], dict]:
    audit: Counter = Counter()
    root = SOURCES / "fashioniq"
    urls = image_urls(root)
    result = []
    taken: set[str] = set()
    for category in CATEGORIES:
        allowed = {f"fashioniq:{i}" for i in read_json(root / f"image_splits/split.{category}.train.json") if i in urls} - evaluation
        pool = []
        for number, item in enumerate(read_json(root / f"captions/cap.{category}.train.json")):
            audit["released"] += 1
            reference, target = f"fashioniq:{item['candidate']}", f"fashioniq:{item['target']}"
            if reference == target or not {reference, target} <= allowed:
                audit["no image link or in evaluation"] += 1
                continue
            if frozenset((item["candidate"], item["target"])) in pairs or target in targets:
                audit["used before"] += 1
                continue
            parts = parse_fashion(item["captions"], category)
            if parts is None or fashion_score(parts) < 2:
                audit["vague, conflicting or not parsed"] += 1
                continue
            row = {"query_id": f"fashioniq:{item['candidate']}:{item['target']}:original", "source": "FashionIQ",
                   "category": category, "reference_ids": [reference], "positive_ids": [target], "hard_negative_ids": [],
                   "source_text": " | ".join(item["captions"]), "source_row": number}
            pool.append(((-min(fashion_score(parts), 4), seeded("fashion", row["query_id"])), row, parts))
        audit[f"usable {category}"] = len(pool)
        limit = -(-CANDIDATES["FashionIQ"] // len(CATEGORIES))
        texts: Counter = Counter()
        kept = 0
        for _, row, parts in sorted(pool, key=lambda entry: entry[0]):
            ids = {*row["reference_ids"], *row["positive_ids"]}
            plain = rewrite_fashion(parts, "description", "")
            if ids & taken or texts[plain] >= 2:
                continue
            texts[plain] += 1
            taken |= ids
            result.append((row, parts))
            kept += 1
            if kept == limit:
                break
        if kept < limit:
            raise RuntimeError(f"Only {kept} usable FashionIQ queries for {category}")
    assign_styles([row for row, _ in result], MIX["FashionIQ"])
    for row, parts in result:
        row["text"] = rewrite_fashion(parts, row["style"], row["query_id"])
        if faults := fashion_faults(parts, row["text"]):
            raise ValueError(f"{row['query_id']}: {faults}")
    return [row for row, _ in result], dict(audit)


def select() -> None:
    for path in (SOURCES, OUTPUT, *PREVIOUS):
        Guard.assert_trainable("Embed train expansion", path)
    evaluation, used, pairs, targets = held_out()
    merit, merit_audit = pick_merit(evaluation, used, targets)
    fashion, fashion_audit = pick_fashion(evaluation, pairs, targets)
    rows = merit + fashion
    for position, row in enumerate(rows):
        row["rank"] = position
    guard_images("Embed train expansion", (i for r in rows for k in IMAGE_FIELDS for i in r[k]))
    write_json(OUTPUT / "candidates.json", rows)
    write_json(OUTPUT / "select_summary.json", {
        "seed": SEED, "method": "src/data/query_rewrite.py, fixed rules, no model", "quota": QUOTA, "candidates": len(rows),
        "by_category": {s: dict(Counter(r["category"] for r in rows if r["source"] == s)) for s in QUOTA},
        "by_style": {s: dict(Counter(r["style"] for r in rows if r["source"] == s)) for s in QUOTA},
        "images": {s: len({i for r in rows if r["source"] == s for k in ("reference_ids", "positive_ids", "hard_negative_ids")
                           for i in r[k]}) for s in QUOTA},
        "audit": {"MERIT": merit_audit, "FashionIQ": fashion_audit},
    })
    print((OUTPUT / "select_summary.json").read_text(encoding="utf-8"))


def local_merit() -> dict[str, dict]:
    """Released MERIT photos that an earlier import already verified on this machine."""
    found = {}
    for name in ("merit", "merit_shoes", "merit_multi"):
        for image_id, item in read_json(EXTERNAL / name / "train_images.json").items():
            path = EXTERNAL / name / item["path"]
            if path.is_file():
                found[f"merit:{image_id}"] = {"path": path, "pixel_sha256": item["pixel_sha256"]}
    return found


def images(workers: int) -> None:
    """Download every candidate photo, then record its size and pixel fingerprint."""
    Guard.assert_trainable("Embed train images", OUTPUT)
    rows = read_json(OUTPUT / "candidates.json")
    needed = {i for r in rows for k in IMAGE_FIELDS for i in r[k]}
    guard_images("Embed train images", needed)
    found = {i: item for i, item in local_merit().items() if i in needed}
    print(f"{len(found)} of {len(needed)} photos are already on disk", flush=True)

    fashion = {i.removeprefix("fashioniq:") for i in needed if i.startswith("fashioniq:")}
    store = ImageStore(OUTPUT / "fashioniq", image_urls(SOURCES / "fashioniq"), workers)
    store.check(fashion)
    for asin in fashion:
        if store.checked[asin]:
            found[f"fashioniq:{asin}"] = {"path": store.root / f"{asin}.jpg", "pixel_sha256": store.checked[asin][0]}
    print(f"FashionIQ: {sum(bool(store.checked[i]) for i in fashion)}/{len(fashion)} photos", flush=True)

    remote = sorted(i.removeprefix("merit:") for i in needed if i.startswith("merit:") and i not in found)
    plan = {"train": {"needed_ids": remote}, "test": {"needed_ids": []}}
    positions = merit_index(OUTPUT / "merit", plan, workers, splits=("train",))["train"]["positions"]
    cache = OUTPUT / "merit/images"
    failures = download_assets("train", positions, cache, workers)
    if failures:
        failures = download_assets("train", {i: positions[i] for i in failures}, cache, workers)
    for image_id in positions:
        if asset := cached_asset(cache, image_id):
            found[f"merit:{image_id}"] = {"path": cache / asset["filename"], "pixel_sha256": asset["pixel_sha256"]}

    def measure(entry: tuple[str, dict]) -> tuple[str, dict]:
        image_id, item = entry
        with Image.open(item["path"]) as image:
            width, height = image.size
            flat = max(ImageStat.Stat(image.convert("L").resize((64, 64))).stddev)
        return image_id, {"path": item["path"].relative_to(ROOT).as_posix(), "pixel_sha256": item["pixel_sha256"],
                          "width": width, "height": height, "contrast": round(flat, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        measured = dict(pool.map(measure, sorted(found.items())))
    write_json(OUTPUT / "images.json", measured)
    write_json(OUTPUT / "download_summary.json", {"needed": len(needed), "ready": len(measured),
                                                  "missing": sorted(needed - measured.keys())})
    print(f"{len(measured)}/{len(needed)} photos ready", flush=True)


def pixel_key(path: Path) -> str:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return sha256(f"{rgb.size}:".encode() + rgb.tobytes()).hexdigest()


def evaluation_pixels() -> set[str]:
    """Fingerprint every Visual 1.212 photo and both MERIT holdouts. Cached, because it reads 32,000 files."""
    corpus = read_json(VISUAL / "corpus_val.json")
    paths = {(VISUAL / row["image_path"]).resolve() for row in corpus}
    for query in read_json(VISUAL / "queries_val.json"):
        paths.update((VISUAL / p).resolve() for p in query.get("reference_paths", []))
    held = fashion_validation()
    validation = {item["pixel_sha256"] for i, item in read_json(EXTERNAL / "fashion_bge/images.json").items()
                  if f"fashioniq:{i}" in held}
    key = sha256("\n".join(sorted(map(str, paths))).encode()).hexdigest()
    saved = OUTPUT / "evaluation_pixels.json"
    if saved.is_file() and (cached := read_json(saved))["paths_sha256"] == key:
        return set(cached["pixels"]) | validation
    ordered = sorted(paths)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pixels = set(pool.map(pixel_key, ordered, chunksize=200))
    for path in (EXTERNAL / "merit/test_images.json", EXTERNAL / "merit_shoes/val_images.json"):
        pixels.update(item["pixel_sha256"] for item in read_json(path).values())
    write_json(saved, {"paths_sha256": key, "photos": len(ordered), "pixels": sorted(pixels)})
    return pixels | validation


def gate_query(row: dict, photos: dict[str, dict], evaluation: set[str], rules: dict) -> tuple[dict | None, str]:
    """Keep a query only when every required photo is clear, distinct and outside evaluation."""
    def usable(image_id: str) -> bool:
        item = photos.get(image_id)
        return bool(item) and (min(item["width"], item["height"]) >= rules["images"]["min_side"]
                               and item["contrast"] >= rules["images"]["min_contrast"]
                               and item["pixel_sha256"] not in evaluation)

    required = [*row["reference_ids"], *row["positive_ids"]]
    if not all(map(usable, required)):
        return None, "reference or target photo missing, small, blank or in evaluation"
    seen = {photos[i]["pixel_sha256"] for i in required}
    if len(seen) != len(required):
        return None, "reference and target show the same photo"
    negatives = []
    for image_id in row["hard_negative_ids"]:
        if usable(image_id) and photos[image_id]["pixel_sha256"] not in seen:
            seen.add(photos[image_id]["pixel_sha256"])
            negatives.append(image_id)
    if row["source"] == "MERIT" and len(negatives) < rules["negatives"]["min_released"]:
        return None, "too few usable hard negatives"
    return {**row, "hard_negative_ids": negatives}, "kept"


def apply_rewrites(rows: list[dict], rewrites: dict) -> list[dict]:
    """Keep the rows that have an offline sentence, written for exactly the same released text."""
    kept = []
    for row in rows:
        written = rewrites["queries"].get(row["query_id"])
        if written is None:
            continue
        if written["source_text"] != row["source_text"]:
            raise ValueError(f"{row['query_id']}: the sentence was written for another released text")
        tags = [f"[REF{i}]" for i in range(1, len(row["reference_ids"]) + 1)] if row["source"] == "MERIT" else []
        if re.findall(r"\[REF\d+\]", written["text"]) != tags:
            raise ValueError(f"{row['query_id']}: reference tags are missing or out of order")
        kept.append({**row, "text": written["text"], "rewrite": rewrites.get("writer", "offline")})
    return kept


def gate() -> None:
    """Apply the photo rules and publish the queries that the 8B teacher will score."""
    Guard.assert_trainable("Embed train gate", OUTPUT)
    rows, photos = read_json(OUTPUT / "candidates.json"), read_json(OUTPUT / "images.json")
    evaluation = evaluation_pixels()
    audit: Counter = Counter()
    ready = []
    for row in rows:
        kept, reason = gate_query(row, photos, evaluation, RULES)
        audit[f"{row['source']}: {reason}"] += 1
        if kept:
            ready.append(kept)
    before, ready = ready, apply_rewrites(ready, read_json(OUTPUT / "rewrites.json"))
    audit["no offline sentence"] = len(before) - len(ready)
    counts = Counter(row["source"] for row in ready)
    if any(counts[source] < quota for source, quota in QUOTA.items()):
        raise RuntimeError(f"Too few queries after the photo rules: {dict(counts)}")
    if len({row["query_id"] for row in ready}) != len(ready):
        raise ValueError("Repeated query ID")
    guard_images("Embed train gate", (i for r in ready for k in IMAGE_FIELDS for i in r[k]))
    write_json(OUTPUT / "ready.json", ready)
    write_json(OUTPUT / "gate_summary.json", {"queries": dict(counts), "audit": dict(audit), "rules": RULES["images"],
                                              "by_category": dict(Counter(f"{r['source']}/{r['category']}" for r in ready))})
    print((OUTPUT / "gate_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("select", "images", "gate"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    {"select": select, "images": lambda: images(args.workers), "gate": gate}[args.phase]()
