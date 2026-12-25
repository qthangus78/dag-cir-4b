"""Prepare review sheets and merge visually approved OACIRR candidates into train."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.import_oacirr_fashion import OUTPUT, digest
from scripts.judge_oacirr_fashion import merge, preview
from scripts.merge_external_cir_train import read_json, write_json
from scripts.rank_oacirr_fashion_queries import DESTINATION, WORK
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard


BASE = Path("data/cirr_distill_visual500_train")
MERGED = Path("data/cirr_distill_visual500_oacirr_query_aware_train")
DECISIONS = {"r": "reject", "u": "uncertain", "d": "near_duplicate", "p": "positive"}


def review_inputs(root: Path) -> tuple[list[dict], dict[str, dict], dict[str, Path], dict[tuple[str, str], str]]:
    DatasetSplitGuard.assert_trainable("OACIRR Fashion review", root)
    DatasetSplitGuard.assert_trainable("OACIRR Fashion predecessor", OUTPUT)
    images_root = (root / "images").resolve()
    DatasetSplitGuard.assert_trainable("OACIRR Fashion review images", images_root)
    old_queries = {r["query_id"]: r for r in read_json(OUTPUT / "queries_train.json")}
    corpus = {r["image_id"]: (root / r["image_path"]).resolve() for r in read_json(root / "corpus_train.json")}
    if any(path.parent != images_root for path in corpus.values()):
        raise ValueError("Review images must be local to the selected Fashion gallery")
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR review images", corpus)
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR review image paths", map(str, corpus.values()))
    rankings = read_json(root / "composed_rankings.json")
    if len(rankings) != len(old_queries) or {r["query_id"] for r in rankings} != old_queries.keys():
        raise ValueError("Rankings must cover the original query sample")
    for ranking in rankings:
        ids = {r["image_id"] for r in ranking["candidates"]}
        if len(ids) != len(ranking["candidates"]) or len(ids) != 4 or not ids <= corpus.keys():
            raise ValueError(f"Invalid candidate list for {ranking['query_id']}")
    with (OUTPUT / "direct_top4_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        prior_decisions = {(r["query_id"], r["image_id"]): r["decision"] for r in csv.DictReader(stream)}
    return rankings, old_queries, corpus, prior_decisions


def boards(root: Path, destination: Path) -> None:
    rankings, queries, corpus, prior = review_inputs(root)
    destination.mkdir(parents=True, exist_ok=True)
    tile, row_height, per_board = 176, 229, 10
    font = ImageFont.load_default(size=15)
    for first in range(0, len(rankings), per_board):
        selection = rankings[first:first + per_board]
        sheet = Image.new("RGB", (tile * 6, row_height * len(selection)), "#e9e9e9")
        drawer = ImageDraw.Draw(sheet)
        for position, ranking in enumerate(selection):
            qid = ranking["query_id"]
            row = queries[qid]
            y = position * row_height
            title = f"{first + position + 1:03d}  {qid.split(':')[-1]}  {row['modification_text']}"
            drawer.rectangle((0, y, tile * 6, y + 39), fill="#e0ebf5")
            drawer.multiline_text((5, y + 1), "\n".join(wrap(title, width=134)), fill="black", font=font, spacing=1)
            candidates = [item["image_id"] for item in ranking["candidates"]]
            for column, (label, key) in enumerate(zip(("Reference", "Target", "1", "2", "3", "4"),
                                                       row["reference_ids"] + row["original_positive_ids"] + candidates,
                                                       strict=True)):
                old = prior.get((qid, key))
                suffix = f" [{old[0]}]" if old else ""
                x = column * tile
                drawer.text((x + 5, y + 42), f"{label}  {key.split(':')[-1]}{suffix}", fill="black", font=font)
                img = preview(corpus[key], tile)
                sheet.paste(img, (x + (tile - img.width) // 2, y + 62))
        sheet.save(destination / f"{first + 1:03d}.jpg", quality=93)


def audit_overlap(root: Path, corpus: dict[str, Path]) -> None:
    selected = set()
    shapes = set()
    for path in corpus.values():
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            selected.add(digest(rgb))
            shapes.add(rgb.size)
    base = CIRRDataset(BASE, split="train", for_training=True)
    paths = {item.image_path for item in base.corpus}
    paths.update(path for query in base.queries for path in query.reference_paths)

    def overlap(path: str) -> str | None:
        with Image.open(path) as image:
            if image.size in shapes or image.size[::-1] in shapes:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                if digest(rgb) in selected:
                    return path
        return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        duplicates = [path for path in pool.map(overlap, sorted(paths)) if path]
    if duplicates:
        raise ValueError(f"Exact pixel matches to the train base: {duplicates[:5]}")
    write_json(root / "overlap_audit.json", {"base": str(BASE), "checked_paths": len(paths), "matches": duplicates})


def finalize(root: Path, decisions_file: Path, merged: Path) -> None:
    rankings, queries, corpus, prior = review_inputs(root)
    reviewed = {}
    for line in decisions_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        number, decisions = line.split()
        if int(number) in reviewed or len(decisions) != 4 or set(decisions) - (DECISIONS.keys() | {"x"}):
            raise ValueError(f"Bad visual-review entry: {line}")
        reviewed[int(number)] = decisions
    if reviewed.keys() != set(range(1, len(rankings) + 1)):
        raise ValueError("Every ranked query must have four reviewed candidates")
    rows = []
    review_records = []
    review_counts: Counter = Counter()
    for number, ranking in enumerate(rankings, 1):
        qid = ranking["query_id"]
        old = queries[qid]
        candidates = []
        approved = []
        for rank, (item, decision) in enumerate(zip(ranking["candidates"], reviewed[number], strict=True), 1):
            key = item["image_id"]
            reused = decision == "x"
            result = prior[qid, key] if reused else DECISIONS[decision]
            if result == "positive":
                approved.append(key)
            candidates.append(key)
            review_counts[result] += 1
            review_records.append({"query_id": qid, "rank": rank, **item, "decision": result,
                                   "review": "prior_direct" if reused else "direct",
                                   "modification_text": old["modification_text"]})
        positives = list(dict.fromkeys(old["positive_ids"] + approved))
        row = {key: value for key, value in old.items() if key != "qwen_proposed_positive_ids"}
        row.update({"top4_outside_ids": candidates, "positive_ids": positives,
                    "confirmed_extra_positive_ids": [key for key in positives if key not in old["original_positive_ids"]],
                    "unjudged_ids": [key for key in candidates if key not in positives],
                    "group_members": list(dict.fromkeys(positives + old["hard_negative_ids"] + candidates))})
        if set(positives) & set(old["hard_negative_ids"]) or not set(row["group_members"]) <= corpus.keys():
            raise ValueError(f"Invalid query labels or image paths for {qid}")
        rows.append(row)
    audit_overlap(root, corpus)
    with (root / "direct_composed_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_records[0]))
        writer.writeheader()
        writer.writerows(review_records)
    write_json(root / "queries_train.json", rows)
    loaded = CIRRDataset(root, split="train", for_training=True)
    if len(loaded.qrels) != len(rows) or not all(Path(item.image_path).is_file() for item in loaded.corpus):
        raise ValueError("Query-aware supplement failed train-loader validation")
    summary = read_json(root / "summary.json")
    summary.update({
        "direct_review": dict(review_counts),
        "reused_review_pairs": sum(r["review"] == "prior_direct" for r in review_records),
        "new_positive_pairs": sum(len(row["positive_ids"]) - len(queries[row["query_id"]]["positive_ids"])
                                  for row in rows),
        "queries_with_new_positives": sum(set(row["positive_ids"]) > set(queries[row["query_id"]]["positive_ids"])
                                          for row in rows),
        "confirmed_extra_positive_pairs": sum(len(row["confirmed_extra_positive_ids"]) for row in rows),
        "positive_counts_per_query": dict(sorted(Counter(len(row["positive_ids"]) for row in rows).items())),
        "hard_negative_counts_per_query": dict(sorted(Counter(len(row["hard_negative_ids"]) for row in rows).items())),
    })
    write_json(root / "summary.json", summary)
    merge(root, BASE, merged)
    print(summary, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DESTINATION)
    parser.add_argument("--boards", type=Path, default=WORK / "boards")
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--merged", type=Path, default=MERGED)
    args = parser.parse_args()
    if args.decisions:
        finalize(args.root, args.decisions, args.merged)
    else:
        boards(args.root, args.boards)


if __name__ == "__main__":
    main()
