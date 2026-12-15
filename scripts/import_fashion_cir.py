"""Select FashionIQ/M-FashionIQ queries and their images for BGE gallery mining."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schemas import DatasetSplitGuard


CATEGORIES = ("dress", "shirt", "toptee")


@dataclass(slots=True, frozen=True)
class Pair:
    reference: str
    target: str
    original: tuple[str, ...]
    mmt: str


def read_json(path: Path) -> list:
    return json.loads(path.read_bytes())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def order(key: str, values: set | list) -> list:
    return sorted(values, key=lambda value: sha256(f"{key}:{value}".encode()).digest())


def load_pairs(root: Path, category: str, split: str, allowed: set[str]) -> list[Pair]:
    def key(row: dict) -> tuple[str, str]:
        return row["candidate"], row["target"]

    original = read_json(root / f"fashioniq/captions/cap.{category}.{split}.json")
    multi = read_json(root / f"m_fashioniq/cap.{category}.{split}.mmt.json")
    captions = {key(row): row["mmt"] for row in multi if isinstance(row["mmt"], str) and row["mmt"].strip()}
    pairs = {}
    for row in original:
        reference, target = key(row)
        if reference in allowed and target in allowed and reference != target and (reference, target) in captions:
            pairs.setdefault((reference, target), Pair(reference, target, tuple(row["captions"]), captions[reference, target]))
    return [pairs[item] for item in order(f"cs419:{split}:{category}:pairs", set(pairs))]


class ImageStore:
    def __init__(self, root: Path, urls: dict[str, list[str]], workers: int) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.urls = urls
        self.workers = workers
        self.checked: dict[str, tuple[str, str] | None] = {}
        self.failures: dict[str, str] = {}

    def fetch(self, image_id: str) -> tuple[str, str] | None:
        cached = self.root / f"{image_id}.jpg"
        for url in self.urls.get(image_id, []):
            try:
                if cached.is_file():
                    data = cached.read_bytes()
                else:
                    with urlopen(Request(url, headers={"User-Agent": "CS419-FashionIQ/1.0"}), timeout=15) as response:
                        data = response.read(12 * 1024 * 1024 + 1)
                    if len(data) > 12 * 1024 * 1024:
                        raise ValueError("image exceeds 12 MiB")
                with Image.open(BytesIO(data)) as image:
                    if image.format != "JPEG" or min(image.size) < 32:
                        raise ValueError("unexpected format or placeholder dimensions")
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    fingerprint = sha256(f"{rgb.size}:".encode() + rgb.tobytes()).hexdigest()
                if not cached.is_file():
                    pending = cached.with_suffix(".part")
                    pending.write_bytes(data)
                    pending.replace(cached)
                return fingerprint, url
            except (OSError, ValueError, URLError) as exc:
                self.failures[image_id] = str(exc)
        return None

    def check(self, ids: set[str]) -> None:
        pending = sorted(ids - self.checked.keys())
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            self.checked.update(zip(pending, pool.map(self.fetch, pending), strict=True))


def image_urls(root: Path) -> dict[str, list[str]]:
    urls: dict[str, list[str]] = {}
    for category in CATEGORIES:
        for line in (root / f"asin2url.{category}.txt").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 2 or not re.fullmatch(r"[A-Z0-9]{10}", fields[0]):
                continue
            image_id, released_url = fields
            parsed = urlsplit(released_url)
            if not parsed.path.startswith("/images/I/"):
                continue
            choices = urls.setdefault(image_id, [])
            normalized = f"https://m.media-amazon.com{parsed.path}"
            if normalized not in choices:
                choices.append(normalized)
    return urls


def merge_fashion_captions(captions: tuple[str, ...]) -> str:
    """Keep the first wording of each distinct FashionIQ attribute clause."""
    seen: set[str] = set()
    clauses: list[str] = []
    for caption in captions:
        for part in re.split(r"(?<!\S)and(?!\S)", caption, flags=re.IGNORECASE):
            clause = part.strip()
            normalized = " ".join(clause.casefold().split()).strip(" .,!?:;")
            key = normalized.removeprefix("is ")
            if key and key not in seen:
                seen.add(key)
                clauses.append(clause)
    if not clauses:
        raise ValueError("FashionIQ captions contain no usable attributes")
    return " and ".join(clauses)


def query(pair: Pair, category: str, split: str, use_mmt: bool) -> dict:
    pair_id = f"{pair.reference}:{pair.target}"
    variant = "mmt" if use_mmt else "original"
    return {
        "source": "M-FashionIQ" if use_mmt else "FashionIQ",
        "original_split": split,
        "category": category,
        "pair_id": pair_id,
        "query_id": f"fashioniq:{pair_id}:{variant}",
        "reference_ids": [pair.reference],
        "positive_ids": [pair.target],
        "hard_negative_ids": [],
        "caption": pair.mmt if use_mmt else merge_fashion_captions(pair.original),
        "other_gallery_relevance": "unjudged",
    }


def build(root: Path, output: Path, workers: int) -> None:
    DatasetSplitGuard.assert_trainable("FashionIQ", root / "fashioniq")
    DatasetSplitGuard.assert_trainable("M-FashionIQ", root / "m_fashioniq")
    store = ImageStore(root / "fashioniq/image_cache", image_urls(root / "fashioniq"), workers)
    splits = {
        (split, category): set(read_json(root / f"fashioniq/image_splits/split.{category}.{split}.json"))
        for split in ("train", "val") for category in CATEGORIES
    }
    val_ids = set().union(*(splits["val", category] for category in CATEGORIES))
    pairs = {
        (split, category): load_pairs(
            root, category, split, splits[split, category] if split == "val" else splits[split, category] - val_ids,
        )
        for split in ("val", "train") for category in CATEGORIES
    }
    quotas = {"dress": (167, 167), "shirt": (167, 166), "toptee": (166, 167)}
    write_json(output / "selection_plan.json", {
        f"{split}/{category}": {
            "pair_quota": 40 if split == "val" else sum(quotas[category]),
            "ordered_pairs": [[pair.reference, pair.target] for pair in options],
        }
        for (split, category), options in pairs.items()
    })

    images: dict[str, dict] = {}
    pixel_owner: dict[str, str] = {}
    used_pairs: set[tuple[str, str]] = set()
    queries: dict[str, list[dict]] = {"val": [], "train": []}
    duplicates: dict[str, str] = {}

    def add_image(image_id: str, category: str, split: str) -> None:
        fingerprint, url = store.checked[image_id]
        pixel_owner[fingerprint] = image_id
        item = images.setdefault(image_id, {"image_id": image_id, "path": f"images/{image_id}.jpg",
                                           "pixel_sha256": fingerprint, "source_url": url,
                                           "original_split": split, "categories": []})
        if category not in item["categories"]:
            item["categories"].append(category)

    def usable(image_id: str) -> bool:
        checked = store.checked[image_id]
        if checked is None:
            return False
        owner = pixel_owner.get(checked[0], image_id)
        if owner != image_id:
            duplicates[image_id] = owner
        return owner == image_id

    for (split, category), options in pairs.items():
        quota = 40 if split == "val" else sum(quotas[category])
        chosen: list[Pair] = []
        index = 0
        while len(chosen) < quota and index < len(options):
            batch = options[index:index + min(128, quota - len(chosen) + 12)]
            index += len(batch)
            store.check({value for pair in batch for value in (pair.reference, pair.target)})
            for pair in batch:
                if len(chosen) == quota:
                    break
                pair_key = (pair.reference, pair.target)
                if pair_key in used_pairs or not all(usable(value) for value in pair_key):
                    continue
                if store.checked[pair.reference][0] == store.checked[pair.target][0]:
                    duplicates[pair.target] = pair.reference
                    continue
                used_pairs.add(pair_key)
                chosen.append(pair)
                for value in pair_key:
                    add_image(value, category, split)
            print(f"{split}/{category}: {len(chosen)}/{quota} verified pairs", flush=True)
        if len(chosen) != quota:
            raise RuntimeError(f"Insufficient verified pairs for {split}/{category}")
        original_count = quota if split == "val" else quotas[category][0]
        for i, pair in enumerate(chosen):
            queries[split].append(query(pair, category, split, i >= original_count))
            if split == "val" and i < 10:
                queries[split].append(query(pair, category, split, True))

    DatasetSplitGuard.assert_no_eval_overlap(
        "FashionIQ", (iid for iid, row in images.items() if row["original_split"] == "train")
    )
    for image_id, row in images.items():
        target = output / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(store.root / f"{image_id}.jpg", target)
    write_json(output / "images.json", images)
    stats = {}
    for split, rows in queries.items():
        write_json(output / f"{split}_queries.json", rows)
        references = {item for row in rows for item in row["reference_ids"]}
        positives = {item for row in rows for item in row["positive_ids"]}
        if split == "val":
            write_json(output / "val_gallery.json", sorted(positives))
        stats[split] = {"pairs": len({row["pair_id"] for row in rows}), "queries": len(rows),
                        "queries_by_source": dict(Counter(row["source"] for row in rows)),
                        "reference_ids": len(references), "positive_ids": len(positives)}
    write_json(output / "summary.json", {
        "splits": stats, "image_ids": len(images),
        "failed_checked_ids": {key: value for key, value in store.failures.items() if store.checked[key] is None},
        "duplicate_checked_ids": duplicates,
    })
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/external_cir/sources"))
    parser.add_argument("--output", type=Path, default=Path("data/external_cir/fashion"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    build(args.sources, args.output, args.workers)
