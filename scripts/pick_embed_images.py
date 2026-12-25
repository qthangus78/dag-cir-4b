"""Build data/embed_train_v1: the train set of the Stage 1 embedder, with the best images for every query.

The folder stands alone: older queries, new queries with their rewritten sentences, and every photo.
Older queries keep their text and use the 8B scores that already exist. The new MERIT and FashionIQ
queries stay ``train_eligible: false`` until ``--teacher`` points at the finished Kaggle output. ``--second``
adds the scores of ``kaggle/embed_teacher_round2.py``, for old and new queries.

    python scripts/pick_embed_images.py
    python scripts/pick_embed_images.py --teacher outputs/embed_teacher/output/embed_teacher \\
        --second outputs/embed_teacher_round2/output/embed_teacher_round2
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Callable
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from embed_teacher import SCORES, STATUS, read_scores
import embed_teacher_round2 as round2
from cir_labels_core import file_hash
from scripts.prepare_embed_train import (
    DATA, OUTPUT as EXPANSION, PREVIOUS, QUOTA, RULES, VISUAL, Guard, fashion_validation, guard_images,
    pixel_key, read_json, shares, write_json,
)
from src.data.embed_labels import ImageRules, choose_images, keep_best

TARGET = DATA / "embed_train_v1"
OLD_SCORES = ROOT / "outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2/teacher-v8-s1-rerank8b-11641.bin"
PACK = ROOT / "outputs/embed_teacher"
SECOND_PACK = ROOT / "outputs/embed_teacher_round2"
KEPT_FIELDS = ("query_id", "source", "category", "original_split", "reference_ids", "modification_text")
RELEASED_NEGATIVES = {"CIRR", "MERIT"}  # The other sources only have negatives proposed by a model.


def old_scores() -> dict[str, tuple[str, dict[str, float]]]:
    with ZipFile(OLD_SCORES) as archive, archive.open("reranked_top20.jsonl") as stream:
        rows = [json.loads(line) for line in stream]
    rows += [json.loads(line) for line in (PREVIOUS[1] / "teacher_top20.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["query_id"]: (r["modification_text"], {c["image_id"]: c["rerank_score"] for c in r["candidates"]}) for r in rows}


def new_scores(folder: Path) -> dict[str, tuple[str, dict[str, float]]]:
    status = json.loads((folder / STATUS).read_bytes())
    expected = read_json(PACK / "expected.json")
    if not status["complete"] or status["fallback_mode"] or status["archive_sha256"] != expected["archive_sha256"]:
        raise ValueError("The teacher output is partial or belongs to another pack")
    rows = read_scores(folder / SCORES)
    if len(rows) != expected["queries"]:
        raise ValueError(f"Expected {expected['queries']} scored queries, found {len(rows)}")
    return {k: (r["modification_text"], dict(zip(r["candidate_ids"], r["scores"], strict=True))) for k, r in rows.items()}


@dataclass(slots=True)
class SecondPass:
    """Scores and embedder ranks of the second 8B pass."""

    scores: dict[str, tuple[str, dict[str, float]]] = field(default_factory=dict)
    ranks: dict[str, dict] = field(default_factory=dict)
    query_ids: list[str] = field(default_factory=list)   # rows of ``nearest``
    gallery_ids: list[str] = field(default_factory=list)  # ``nearest`` holds positions in this list
    nearest: np.ndarray | None = None

    @classmethod
    def load(cls, folder: Path) -> SecondPass:
        status, expected = (json.loads(p.read_bytes()) for p in (folder / round2.STATUS, SECOND_PACK / "expected.json"))
        if not status["complete"] or status["fallback_mode"] or status["archive_sha256"] != expected["archive_sha256"]:
            raise ValueError("The second teacher output is partial or belongs to another pack")
        archive = SECOND_PACK / "dataset/embed_teacher_round2.bin"
        if file_hash(archive) != expected["archive_sha256"]:
            raise ValueError("The pack of the second teacher pass changed")
        manifest = json.loads(ZipFile(archive).read("manifest.json"))
        scores: dict[str, tuple[str, dict[str, float]]] = {}
        for row in round2.read_rows(folder / round2.SCORES):
            text, known = scores.setdefault(row["query_id"], (row["modification_text"], {}))
            fresh = dict(zip(row["candidate_ids"], row["scores"], strict=True))
            if text != row["modification_text"] or known.keys() & fresh.keys():
                raise ValueError(f"The second pass scored a pair twice or changed its sentence: {row['query_id']}")
            known.update(fresh)
        ranks = {r["query_id"]: r for r in round2.read_rows(folder / round2.RANKS)}
        nearest = np.load(folder / round2.NEAREST)
        query_ids = [q["query_id"] for q in manifest["queries"]]
        if (ranks.keys() != set(query_ids) or len(nearest) != len(query_ids) or not scores.keys() <= ranks.keys()
                or sum(len(known) for _, known in scores.values()) != status["pairs"]):
            raise ValueError("The second teacher output misses queries")
        return cls(scores, ranks, query_ids, manifest["gallery_ids"], nearest)

    def merge(self, query_id: str, text: str, known: dict[str, float]) -> dict[str, float]:
        """Add the new scores of one query. Both passes must have read the same sentence."""
        if query_id not in self.scores:
            return known
        scored_text, fresh = self.scores[query_id]
        if scored_text != text or fresh.keys() & known.keys():
            raise ValueError(f"The second pass scored another sentence or repeated a pair: {query_id}")
        return known | fresh

    def nearest_in(self, query_ids: list[str], corpus_ids: list[str]) -> np.ndarray:
        """Nearest photos per train query as positions in the final gallery. -1 marks a photo that is gone."""
        position = {i: n for n, i in enumerate(corpus_ids)}
        moved = np.array([position.get(i, -1) for i in self.gallery_ids], dtype=np.int32)
        row = {i: n for n, i in enumerate(self.query_ids)}
        near = self.nearest[[row[i] for i in query_ids]]
        return np.where(near < 0, -1, moved[near])

    def near_photos(self) -> dict[str, list[str]]:
        rows = zip(self.query_ids, self.nearest if self.nearest is not None else (), strict=True)
        return {query_id: [self.gallery_ids[n] for n in row if n >= 0] for query_id, row in rows}


def visual_photos() -> dict[str, Path]:
    """Every reference and matching photo of the Visual 1.212 queries."""
    queries = read_json(VISUAL / "queries_val.json")
    paths = {row["image_id"]: VISUAL / row["image_path"] for row in read_json(VISUAL / "corpus_val.json")}
    for query in queries:
        paths.update(zip(query["reference_ids"], (VISUAL / p for p in query.get("reference_paths", []))))
    return {i: paths[i] for q in queries for k in ("reference_ids", "target_hard", "positive_ids") for i in q.get(k) or []}


def photo_sketch(path: Path) -> str:
    """256 brightness steps and an 8x8 color picture, in hex. A resized or recompressed copy stays close."""
    with Image.open(path) as image:
        image.draft("RGB", (256, 256))
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    grey = np.asarray(rgb.convert("L").resize((17, 16), Image.Resampling.LANCZOS), dtype=np.int16)
    return (np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes() + rgb.resize((8, 8), Image.Resampling.BOX).tobytes()).hex()


def fingerprints(paths: dict[str, Path], make: Callable[[Path], str], name: str) -> dict[str, str]:
    """Read photos once and keep the result next to the new queries."""
    saved = EXPANSION / name
    known = read_json(saved) if saved.is_file() else {}
    missing = sorted(paths.keys() - known.keys())
    if missing:
        with ProcessPoolExecutor(max_workers=6) as pool:
            known.update(zip(missing, pool.map(make, [paths[i] for i in missing], chunksize=100), strict=True))
        write_json(saved, known)
    return {i: known[i] for i in paths}


def photo_pixels(paths: dict[str, Path]) -> dict[str, str]:
    return fingerprints(paths, pixel_key, "photo_pixels.json")


def near_copies(sketches: dict[str, str], originals: dict[str, str], rules: dict) -> set[str]:
    """IDs of the photos that show the same picture as one of the originals, at another size or quality."""
    if not sketches or not originals:
        return set()

    def split(values) -> tuple[np.ndarray, np.ndarray]:
        raw = np.frombuffer(bytes.fromhex("".join(values)), dtype=np.uint8).reshape(len(values), -1)
        return raw[:, :32].copy().view(np.uint64), raw[:, 32:].astype(np.int16)

    ids = list(sketches)
    bits, colors = split(list(sketches.values()))
    found = set()
    for other_bits, other_colors in zip(*split(list(originals.values())), strict=True):
        rows = np.flatnonzero(np.bitwise_count(bits ^ other_bits).sum(axis=1) <= rules["max_bits"])
        difference = np.abs(colors[rows] - other_colors).mean(axis=1)
        found.update(ids[n] for n in rows[difference < rules["max_difference"]])
    return found


def shared_photos(pixels: dict[str, str], ids: set[str], visual_pixels: set[str]) -> set[str]:
    """IDs of the photos that a Visual 1.212 query uses as a reference or a match, by name or by content."""
    return {i for i, value in pixels.items() if i in ids or value in visual_pixels}


def excluded_photos(ids) -> set[str]:
    """Photos of the sources that this train set does not use. Older 8B shortlists still hold some."""
    return {i for i in ids if i.startswith(tuple(RULES["excluded_photos"]))}


def photo_sketches(paths: dict[str, Path]) -> dict[str, str]:
    return fingerprints(paths, photo_sketch, "photo_sketches.json")


def unsafe_photos(paths: dict[str, Path]) -> dict[str, set[str]]:
    """Photos that must stay out of the train set, by reason."""
    visual = visual_photos()
    shared = shared_photos(photo_pixels(paths), set(visual), set(photo_pixels(visual).values()))
    return {"validation photo": fashion_validation() & paths.keys(), "excluded source": excluded_photos(paths),
            "Visual 1.212 photo": shared,
            "near copy of a Visual 1.212 photo": near_copies(photo_sketches(paths), photo_sketches(visual), RULES["visual_copies"]) - shared}


def gather(paths: dict[str, Path], folder: Path) -> dict[str, str]:
    """Put every photo in one folder. Hard links need no extra space, another drive gets a copy."""
    folder.mkdir(parents=True, exist_ok=True)
    names = {i: f"{i.replace(':', '_')}{path.suffix.lower()}" for i, path in paths.items()}
    if len({name.lower() for name in names.values()}) != len(names):
        raise ValueError("Two photos would share one file name")
    present = {entry.name for entry in os.scandir(folder)}

    def place(image_id: str) -> None:
        source, target = paths[image_id], folder / names[image_id]
        if target.name in present:
            if target.samefile(source) or target.stat().st_size == source.stat().st_size:
                return
            target.unlink()
        try:
            os.link(source, target)
        except FileExistsError:  # Another build is writing here. A copy could overwrite an original through its link.
            raise
        except OSError:
            shutil.copy2(source, target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(place, names))
    for name in present - set(names.values()):  # Photos of an earlier build that no query uses now.
        (folder / name).unlink()
    return {i: f"{folder.name}/{name}" for i, name in names.items()}


def labelled(row: dict, choice, scores: dict[str, float], eligible: bool) -> dict:
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return {**row, "positive_ids": choice.positive_ids, "hard_negative_ids": choice.hard_negative_ids,
            "hard_negative_weights": choice.hard_negative_weights, "ignore_ids": choice.ignore_ids,
            "dropped_negative_ids": choice.dropped_negative_ids, "target_score": choice.target_score,
            "teacher_ids": [i for i, _ in ranked], "teacher_scores": [s for _, s in ranked],
            "train_eligible": eligible, "valid_for_submission": False}


def relabel(query: dict, known: dict[str, float], unsafe: set[str], rules: ImageRules, copies: set[str] = frozenset()):
    """Choose the images of a query. Evaluation photos are removed first, so safe ones take their place.

    ``copies`` show the same picture as a target, so they never become negatives.
    """
    def safe(ids) -> list[str]:
        return [i for i in ids if i not in unsafe]

    return choose_images(query["target_hard"], query["reference_ids"],
                         safe(query["hard_negative_ids"]) if query["source"] in RELEASED_NEGATIVES else (), known, rules,
                         safe(query.get("qwen32b_positive", ())),
                         [*safe(query.get("confirmed_extra_positive_ids", ())), *sorted(copies)])


def previous_queries(paths: dict[str, Path], second: SecondPass) -> list[tuple[str, dict, dict[str, float]]]:
    """Queries that already have 8B scores, without labels proposed by a closed tool."""
    scores = old_scores()
    held = fashion_validation()
    rows = []
    for folder in PREVIOUS:
        for item in read_json(folder / "corpus_train.json"):
            paths.setdefault(item["image_id"], folder / item["image_path"])
        for query in read_json(folder / "queries_train.json"):
            source, split = query["source"], query.get("original_split")
            if source in RULES["excluded_sources"] or split in RULES["excluded_splits"].get(source, ()):
                continue
            if query["query_id"] not in scores or held & {*query["reference_ids"], *query["target_hard"]}:
                continue
            text, known = scores[query["query_id"]]
            if text != query["modification_text"]:
                raise ValueError(f"The 8B model scored another sentence: {query['query_id']}")
            for image_id, path in zip(query["reference_ids"], query.get("reference_paths", [])):
                paths.setdefault(image_id, folder / path)
            rows.append((folder.name, query, second.merge(query["query_id"], text, known)))
    return rows


def expansion_queries(paths: dict[str, Path], teacher: Path | None, second: SecondPass) -> list[tuple[str, dict, dict[str, float]]]:
    """New MERIT and FashionIQ queries, in the same shape as the older ones."""
    ready, photos = read_json(EXPANSION / "ready.json"), read_json(EXPANSION / "images.json")
    scores = new_scores(teacher) if teacher else {}
    if teacher and scores.keys() != {q["query_id"] for q in ready}:
        raise ValueError("The scored queries differ from ready.json. Build the teacher pack again.")
    rows = []
    for query in ready:
        text, known = scores.get(query["query_id"], (query["text"], {}))
        if text != query["text"]:
            raise ValueError(f"The 8B model scored another sentence: {query['query_id']}")
        for image_id in (*query["reference_ids"], *query["positive_ids"], *query["hard_negative_ids"]):
            paths.setdefault(image_id, ROOT / photos[image_id]["path"])
        rows.append((EXPANSION.name, {
            "query_id": query["query_id"], "source": query["source"], "category": query["category"], "original_split": "train",
            "reference_ids": query["reference_ids"], "modification_text": text, "source_text": query["source_text"],
            "rewrite": query.get("rewrite", "rules-v1"), "target_hard": query["positive_ids"],
            "hard_negative_ids": query["hard_negative_ids"]}, second.merge(query["query_id"], text, known)))
    return rows


def locate(ids: set[str], paths: dict[str, Path]) -> None:
    """Find the photos that only a teacher shortlist names. FashionIQ shortlists can hold older gallery photos."""
    for image_id in sorted(i for i in ids - paths.keys() if i.startswith("fashioniq:")):
        asin = image_id.removeprefix("fashioniq:")
        options = (DATA / f"external_cir/fashion_bge/images/{asin}.jpg", EXPANSION / f"fashioniq/{asin}.jpg")
        if found := next((p for p in options if p.is_file()), None):
            paths[image_id] = found


def teaches(row: dict) -> bool:
    """A new query needs something to rank below its target: a hard negative, or photos that score clearly lower."""
    worse = sum(s < row["target_score"] / 2 for i, s in zip(row["teacher_ids"], row["teacher_scores"], strict=True)
                if i not in row["positive_ids"])
    return bool(row["hard_negative_ids"]) or worse >= RULES["positives"]["min_clearly_worse"]


def label_queries(rows: list[tuple[str, dict, dict[str, float]]], unsafe: set[str], rules: ImageRules, second: SecondPass,
                  scored: bool, sketches: dict[str, str]) -> tuple[list[dict], Counter]:
    """Choose the photos of every query and drop the queries that cannot be trusted."""
    result, dropped = [], Counter()
    near = second.near_photos()
    for origin, query, known in rows:
        if unsafe & {*query["reference_ids"], *query["target_hard"]}:
            dropped[f"{query['source']}: reference or target is an evaluation photo"] += 1
            continue
        known = {i: score for i, score in known.items() if i not in unsafe}
        others = {*query["hard_negative_ids"], *known, *near.get(query["query_id"], ())} - unsafe
        others -= {*query["target_hard"], *query["reference_ids"]}
        copies = near_copies({i: sketches[i] for i in sorted(others) if i in sketches},
                             {i: sketches[i] for i in query["target_hard"] if i in sketches}, RULES["target_copies"])
        choice = relabel(query, known, unsafe, rules, copies)
        if second.ranks and choice.target_score is None:  # The second pass scored every target it was asked for.
            dropped[f"{query['source']}: the target has no 8B score"] += 1
            continue
        if choice.target_score is not None and choice.target_score < rules.min_target_score:
            dropped[f"{query['source']}: the 8B model rejects the target"] += 1
            continue
        new = origin == EXPANSION.name
        row = {k: query[k] for k in (*KEPT_FIELDS, "source_text", "rewrite") if k in query and (new or k in KEPT_FIELDS)}
        row |= {"target_hard": query["target_hard"], "origin": origin, "target_copy_ids": sorted(copies)}
        if rank := second.ranks.get(query["query_id"]):  # Places of the target with the released 2B embedder.
            row |= {"base_rank": rank["target_rank"], "text_only_rank": rank["text_rank"]}
        row = labelled(row, choice, known, scored or not new)
        if new and scored and not teaches(row):
            dropped[f"{query['source']}: nothing scores clearly below the target"] += 1
            continue
        result.append(row)
    return result, dropped


def within_quota(rows: list[dict]) -> list[dict]:
    """Keep the new queries whose target the 8B model trusts most, up to the quota of each source."""
    kept: set[str] = set()
    for source, quota in QUOTA.items():
        pool = [r for r in rows if r["source"] == source and r["origin"] == EXPANSION.name]
        planned = shares(dict(Counter(r["category"] for r in pool)), quota)
        print(f"{source}: {len(pool)} usable, keep {sum(planned.values())} of {quota}", flush=True)
        kept |= keep_best([(r["query_id"], r["category"], r["target_score"]) for r in pool], planned)
    return [r for r in rows if r["origin"] != EXPANSION.name or r["query_id"] in kept]


def main(teacher: Path | None, second_folder: Path | None) -> None:
    folders = [p for p in (teacher, second_folder) if p]
    for path in (*PREVIOUS, EXPANSION, TARGET, OLD_SCORES, PACK, SECOND_PACK, *folders):
        Guard.assert_trainable("Embed train set", path)
    if second_folder and not teacher:
        raise ValueError("The second pass needs the scores of the first one: add --teacher")
    summary_file = TARGET / "summary.json"
    if summary_file.is_file() and read_json(summary_file)["stage"] == "final":
        raise FileExistsError(f"{TARGET} already holds the final labels. Move it before you build again.")
    rules = ImageRules.from_config(RULES)
    second = SecondPass.load(second_folder) if second_folder else SecondPass()
    paths: dict[str, Path] = {}
    rows = previous_queries(paths, second) + expansion_queries(paths, teacher, second)
    label_fields = ("reference_ids", "target_hard", "hard_negative_ids", "qwen32b_positive", "confirmed_extra_positive_ids")
    named = {i for _, q, known in rows for i in (*known, *(i for k in label_fields for i in q.get(k) or ()))}
    locate(named, paths)
    reasons = unsafe_photos({i: paths[i] for i in named if i in paths})
    unsafe = set().union(*reasons.values()) | excluded_photos(named)
    sketches = photo_sketches({i: paths[i] for i in named if i in paths})
    queries, dropped = label_queries(rows, unsafe, rules, second, teacher is not None, sketches)
    if teacher:
        queries = within_quota(queries)
    visual = {q["query_id"] for q in read_json(VISUAL / "queries_val.json")}
    if len({q["query_id"] for q in queries}) != len(queries) or visual & {q["query_id"] for q in queries}:
        raise ValueError("Repeated or evaluation query in the train set")
    gallery = sorted({i for q in queries for k in ("positive_ids", "hard_negative_ids", "teacher_ids") for i in q[k]})
    used = {*gallery, *(i for q in queries for i in q["reference_ids"])}
    if lost := sorted(i for i in used if i not in paths or not paths[i].is_file()):
        raise FileNotFoundError(f"{len(lost)} photos are missing, first {lost[:3]}")
    guard_images("Embed train set", used)
    if left := used & unsafe:
        raise ValueError(f"{len(left)} photos must stay out of the train set, first {sorted(left)[:3]}")
    files = gather({i: paths[i] for i in sorted(used)}, TARGET / "images")
    for query in queries:
        query["reference_paths"] = [files[i] for i in query["reference_ids"]]
    corpus = [{"image_id": i, "image_path": files[i], "metadata": {"source": i.split(":")[0] if ":" in i else "CIRR"}}
              for i in gallery]
    write_json(TARGET / "queries_train.json", queries)
    write_json(TARGET / "corpus_train.json", corpus)
    if second_folder:
        np.save(TARGET / "nearest_100.npy", second.nearest_in([q["query_id"] for q in queries], gallery))
    write_json(summary_file, {
        "stage": "final" if teacher else "waiting for 8B scores", "queries": len(queries), "gallery": len(corpus), "photos": len(files),
        "by_source": dict(Counter(q["source"] for q in queries)),
        "new_queries": dict(Counter(q["source"] for q in queries if q["origin"] == EXPANSION.name)),
        "train_eligible": sum(q["train_eligible"] for q in queries),
        "scored_pairs": dict(Counter(q["source"] for q in queries for _ in q["teacher_ids"])),
        "hard_negatives": dict(Counter(q["source"] for q in queries for _ in q["hard_negative_ids"])),
        "unscored_hard_negatives": dict(Counter(q["source"] for q in queries for i in q["hard_negative_ids"]
                                                if q["train_eligible"] and i not in q["teacher_ids"])),
        "unscored_targets": dict(Counter(q["source"] for q in queries if q["target_score"] is None)),
        "photos_left_out": {reason: len(ids) for reason, ids in reasons.items()}, "queries_left_out": dict(sorted(dropped.items())),
        "target_copies_ignored": dict(Counter(q["source"] for q in queries for _ in q["target_copy_ids"])),
        "disputed_negatives": dict(Counter(q["source"] for q in queries for i, w in zip(q["hard_negative_ids"], q["hard_negative_weights"])
                                           if q["source"] in RELEASED_NEGATIVES and w == rules.disputed_weight)),
        "without_hard_negative": dict(Counter(q["source"] for q in queries if not q["hard_negative_ids"])),
        "released_negatives_dropped_by_8b": dict(Counter(q["source"] for q in queries for _ in q["dropped_negative_ids"])),
        "released_targets_ignored": dict(Counter(q["source"] for q in queries for _ in {*q["target_hard"]} - {*q["positive_ids"]})),
        "extra_positives": dict(Counter(q["source"] for q in queries for _ in {*q["positive_ids"]} - {*q["target_hard"]})),
        "scores_sha256": {str(p.relative_to(ROOT).as_posix()): file_hash(p) for p in
                          ([teacher.resolve() / SCORES] if teacher else []) + ([second_folder.resolve() / round2.SCORES] if second_folder else [])},
        "rules": RULES, "valid_for_submission": False})
    print(summary_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, help="Folder with teacher_scores.jsonl from the first Kaggle run")
    parser.add_argument("--second", type=Path, help="Folder with round2_scores.jsonl from the second Kaggle run")
    args = parser.parse_args()
    main(args.teacher, args.second)
