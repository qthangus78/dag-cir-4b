"""Build the 152-query i-CIR evaluation sample from the official dataset browser."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.schemas import DatasetSplitGuard

BROWSER = "https://vrg.fel.cvut.cz/icir/browser/"
LICENSE = (
    "https://huggingface.co/datasets/billpsomas/icir/resolve/"
    "e880775838579aa7ecedda1ba80a5b49ee5136af/LICENSE"
)
QUERY_COUNTS = {"furniture": 59, "decor": 50, "art": 43}
GALLERY_COUNT = 1000
EXPECTED_MISSING = {("handpainted_bunny_box", "next to a plant"): 1}


def fetch(url: str) -> bytes:
    for delay in (1, 2, 4, None):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError, OSError) as exc:
            if delay is None or (
                isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429
            ):
                raise
            time.sleep(delay)
    raise AssertionError("Unreachable download state")


def interleave(rows: Iterable[Iterable[str]]) -> list[str]:
    return list(dict.fromkeys(
        key for column in itertools.zip_longest(*rows) for key in column if key is not None
    ))


def build_sample(
    instances: list[dict[str, Any]],
    excluded_negatives: set[str],
) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    assets: dict[str, dict[str, str]] = {}
    required: set[str] = set()
    candidate_queues: list[list[str]] = []
    queries: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    missing: dict[tuple[str, str], int] = {}

    def remember(tiles: list[dict[str, str]], instance: str, domain: str) -> list[str]:
        keys = []
        for tile in tiles:
            key = tile["k"]
            if not re.fullmatch(r"[0-9a-f]{16}", key):
                raise ValueError(f"Invalid browser image key: {key!r}")
            source = {"instance": instance, "domain": domain, "source_filename": tile["f"]}
            if assets.setdefault(key, source) != source:
                raise ValueError(f"Conflicting provenance for browser image {key}")
            keys.append(key)
        return keys

    for item in sorted(instances, key=lambda item: item["id"]):
        domain = next((tag for tag in item["vc"].split(" \u2192 ") if tag in QUERY_COUNTS), None)
        if domain is None:
            continue
        instance = item["id"]
        references = remember(item["q"], instance, domain)
        positives = [remember(mod["pos"], instance, domain) for mod in item["mods"]]
        required.update(references)
        required.update(itertools.chain.from_iterable(positives))
        hard_negative_queues = []
        for mod_index, (mod, positive) in enumerate(zip(item["mods"], positives, strict=True)):
            if not positive:
                raise ValueError(f"No displayed positives for {instance}: {mod['t']}")
            if mod["n"] != len(positive):
                missing[instance, mod["t"]] = mod["n"] - len(positive)
            for ref_index, reference in enumerate(references):
                negatives = interleave(
                    remember(row, instance, domain)
                    for row in (item["vis"][ref_index], mod["txt"], mod["comp"][ref_index])
                )
                hard_negative_queues.append(negatives)
                queries.append({
                    "query_id": f"icir:{instance}:{ref_index + 1}:{mod_index + 1}",
                    "instance": instance,
                    "domain": domain,
                    "reference_ids": [reference],
                    "reference_paths": [f"images/{reference}.webp"],
                    "modification_text": mod["t"],
                    "positive_ids": positive,
                    "source_positive_count": mod["n"],
                    "hard_negative_ids": negatives,
                })
                counts[domain] += 1
        candidate_queues.append(interleave(hard_negative_queues))

    if counts != QUERY_COUNTS or missing != EXPECTED_MISSING:
        raise ValueError(f"i-CIR browser data changed: queries={dict(counts)}, missing={missing}")

    references = {key for query in queries for key in query["reference_ids"]}
    if references.intersection(key for query in queries for key in query["positive_ids"]):
        raise ValueError("A browser image is both a reference and a positive")
    extra = [key for key in interleave(candidate_queues) if key not in required and key not in excluded_negatives]
    negative_count = GALLERY_COUNT - len(required - references)
    if not 0 <= negative_count <= len(extra):
        raise ValueError(f"Cannot select {GALLERY_COUNT} gallery images")
    selected = required.union(extra[:negative_count])
    gallery = selected - references
    galleries: dict[str, list[str]] = {}
    for key in sorted(gallery):
        galleries.setdefault(assets[key]["instance"], []).append(key)
    for query in queries:
        query["group_members"] = galleries[query["instance"]]
        positive = set(query["positive_ids"])
        query["hard_negative_ids"] = [
            key for key in query["hard_negative_ids"] if key in gallery and key not in positive
        ]

    corpus = [
        {"image_id": key, "image_path": f"images/{key}.webp", "metadata": assets[key]}
        for key in sorted(gallery)
    ]
    summary = {
        "dataset": "i-CIR",
        "browser_url": BROWSER,
        "license_url": LICENSE,
        "image_variant": "official browser thumbnails (WebP)",
        "train_eligible": False,
        "valid_for_submission": False,
        "query_counts": dict(counts),
        "instances": len(galleries),
        "image_count": len(selected),
        "gallery_count": len(gallery),
        "reference_only_count": len(references),
        "positive_image_count": len(required - references),
        "sampled_hard_negative_image_count": len(selected - required),
        "missing_browser_positives": [
            {"instance": instance, "modification_text": text, "count": count}
            for (instance, text), count in missing.items()
        ],
    }
    return {key: assets[key] for key in sorted(selected)}, corpus, queries, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "icir_eval_1000")
    parser.add_argument("--reuse-images-from", type=Path, help="Use verified WebP files from an earlier import.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")

    page = fetch(BROWSER)
    match = re.search(rb'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    if match is None:
        raise ValueError("Cannot find the i-CIR browser index")
    index = match.group(1)
    instances = json.loads(index)
    license_text = fetch(LICENSE)
    print(f"Preparing {GALLERY_COUNT} gallery images plus i-CIR references.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".icir-", dir=output.parent) as temporary:
        package = Path(temporary) / "sample"
        images = package / "images"
        images.mkdir(parents=True)

        def download(key: str) -> str:
            destination = images / f"{key}.webp"
            existing = args.reuse_images_from / destination.name if args.reuse_images_from else None
            if existing is not None and existing.is_file():
                shutil.copyfile(existing, destination)
            else:
                destination.write_bytes(fetch(f"{BROWSER}thumbs/{key}.webp"))
            with Image.open(destination, formats=["WEBP"]) as image:
                image.load()
            return hashlib.sha256(destination.read_bytes()).hexdigest()

        digests: dict[str, str] = {}
        excluded_negatives: set[str] = set()
        with ThreadPoolExecutor(max_workers=12) as pool:
            while True:
                assets, corpus, queries, summary = build_sample(instances, excluded_negatives)
                pending = [key for key in assets if key not in digests]
                digests.update(zip(pending, pool.map(download, pending), strict=True))
                required = {
                    key for query in queries for key in query["reference_ids"] + query["positive_ids"]
                }
                seen = {digests[key] for key in required}
                duplicates = set()
                for key in sorted(assets.keys() - required):
                    digest = digests[key]
                    if digest in seen:
                        duplicates.add(key)
                    seen.add(digest)
                if not duplicates:
                    break
                excluded_negatives.update(duplicates)
                for key in duplicates:
                    (images / f"{key}.webp").unlink()
                print(f"Replacing {len(duplicates)} duplicate negative images.", flush=True)

        summary["browser_index_sha256"] = hashlib.sha256(index).hexdigest()
        summary["duplicate_negative_images_removed"] = len(excluded_negatives)
        (package / DatasetSplitGuard.EVAL_ONLY_MARKER).write_text(
            "i-CIR: evaluation only. Training and fine-tuning are prohibited.\n",
            encoding="utf-8",
        )
        (package / "LICENSE").write_bytes(license_text)
        for name, value in (
            ("corpus_val", corpus),
            ("queries_val", queries),
            ("image_provenance", assets),
            ("summary", summary),
        ):
            (package / f"{name}.json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        package.rename(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

