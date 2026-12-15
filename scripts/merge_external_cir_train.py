"""Build a unified CIRR train manifest from CIRR, FashionIQ and MERIT."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pixel_hash(path: str | Path) -> str:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return sha256(f"{rgb.size}:".encode() + rgb.tobytes()).hexdigest()


def relative_path(path: Path, output: Path) -> str:
    return Path(os.path.relpath(path.resolve(), output)).as_posix()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_fashion_gallery(queries: list[dict], gallery: list[str], rankings: dict[str, list[str]],
                           size: int) -> list[str]:
    """Keep every label, then replay the miner's round robin within its pixel-filtered gallery."""
    eligible = set(gallery)
    selected = {i for q in queries for i in (*q["positive_ids"], *q["hard_negative_ids"])}
    if not selected <= eligible:
        raise ValueError("FashionIQ source gallery is missing labeled images")
    if not len(selected) <= size <= len(eligible):
        raise ValueError(f"FashionIQ gallery size must be between {len(selected)} and {len(eligible)}")
    if rankings.keys() != {q["query_id"] for q in queries}:
        raise ValueError("FashionIQ rankings do not match train queries")
    order = sorted(rankings, key=lambda key: sha256(f"cs419:bge:gallery:{key}".encode()).digest())
    for rank in zip(*(rankings[key] for key in order), strict=True):
        for image_id in rank:
            if len(selected) == size:
                break
            if image_id in eligible:
                selected.add(image_id)
        if len(selected) == size:
            break
    if len(selected) != size:
        raise ValueError(f"FashionIQ rankings only cover {len(selected)} eligible images")
    return sorted(selected)


def verify_multi(source: Path, queries: list[dict], gallery: list[str], images: dict, held_ids: set[str]) -> None:
    """Restrict the test-to-train exception to complete rows from the filtered MERIT plan."""
    plan = read_json(source / "selection_plan.json")["test"]
    planned = {q["query_id"]: q for q in plan["queries"]}
    held = set()
    for name, split, count in (("merit", "test", 80), ("merit_shoes", "val", 30)):
        cohort = read_json(source.parent / name / f"{split}_queries.json")
        if len(cohort) != count:
            raise ValueError(f"Incomplete MERIT evaluation cohort: {name}")
        held.update(q["query_id"] for q in cohort)
    if not queries or held & planned.keys() or held_ids.intersection(plan["needed_ids"]):
        raise ValueError("Invalid MERIT multi plan or overlap with evaluation")

    labels: set[str] = set()
    for row in queries:
        key = row["query_id"]
        if (row["source"] != "MERIT" or key != f"merit:test:{row['released_query_id']}"
                or key not in planned or any(row[k] != v for k, v in planned[key].items())):
            raise ValueError(f"Unexpected MERIT multi query: {key}")
        refs = {images[i]["canonical_id"] for i in row["reference_ids"]}
        pos = {images[i]["canonical_id"] for i in row["positive_ids"]}
        neg = {images[i]["canonical_id"] for i in row["hard_negative_ids"] if i in images} - pos - refs
        if (min(len(pos), len(neg)) < 2 or pos != set(row["gallery_positive_ids"])
                or neg != set(row["gallery_hard_negative_ids"])):
            raise ValueError(f"Invalid MERIT multi labels: {key}")
        labels.update(pos | neg)
    if labels != set(gallery):
        raise ValueError("Unexpected MERIT multi gallery")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cirr", type=Path, default=Path("data/CIRR"))
    parser.add_argument("--external", type=Path, default=Path("data/external_cir"))
    parser.add_argument("--output", type=Path, help="Defaults to data/cirr_augmented[_multi]")
    parser.add_argument("--include-merit-multi", action="store_true",
                        help="Add the filtered MERIT test subset outside the two frozen evaluation cohorts")
    parser.add_argument("--fashion-gallery-size", type=int,
                        help="FashionIQ images to retain (default: 2500 with --include-merit-multi, otherwise all)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.include_merit_multi and args.fashion_gallery_size is None:
        args.fashion_gallery_size = 2500
    fashion, merit, shoes = (args.external / name for name in ("fashion_bge", "merit", "merit_shoes"))
    if args.output is None:
        args.output = Path("data/cirr_augmented_multi" if args.include_merit_multi else "data/cirr_augmented")
    external_sources = [fashion, merit, shoes]
    if args.include_merit_multi:
        external_sources.append(args.external / "merit_multi")
    for path in (args.cirr, args.output, *external_sources):
        DatasetSplitGuard.assert_trainable("CIRR augmented train", path)

    cirr = CIRRDataset(args.cirr, split="train", for_training=True)
    val = CIRRDataset(args.cirr, split="val")
    test = CIRRDataset(args.cirr, split="test1")
    held_cirr = val.corpus + test.corpus
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        held_pixels = set(pool.map(pixel_hash, (row.image_path for row in held_cirr)))
        print(f"Checked {len(held_cirr)} CIRR evaluation images", flush=True)
        train_hashes = list(pool.map(pixel_hash, (row.image_path for row in cirr.corpus)))
        print(f"Checked {len(train_hashes)} CIRR train images", flush=True)
    cirr_overlap = sum(value in held_pixels for value in train_hashes)
    held_ids = {row.image_id for row in held_cirr}
    held_external = (
        (fashion, "images.json", "val"),
        (merit, "test_images.json", None),
        (shoes, "val_images.json", None),
    )
    for source, name, split in held_external:
        for row in read_json(source / name).values():
            if split is None or row["original_split"] == split:
                held_pixels.add(row["pixel_sha256"])
                held_ids.add(row["image_id"])

    # Keep official CIRR IDs and group membership, even where released CIRR images share pixels.
    gallery = {row.image_id: Path(row.image_path) for row in cirr.corpus}
    images = gallery.copy()
    pixel_ids: dict[str, str] = {}
    image_hashes = dict(zip(gallery, train_hashes, strict=True))
    for fingerprint, row in zip(train_hashes, cirr.corpus, strict=True):
        pixel_ids.setdefault(fingerprint, row.image_id)
    queries = [{
        "query_id": row.query_id, "base_query_id": f"cirr:train:{row.query_id}",
        "source": "CIRR", "original_split": "train", "reference_ids": row.reference_ids,
        "modification_text": row.modification_text, "group_members": row.group_members,
        "positive_ids": sorted(cirr.qrels[row.query_id].positive_ids),
        "hard_negative_ids": sorted(cirr.qrels[row.query_id].hard_negative_ids),
    } for row in cirr.queries]
    source_counts = {"CIRR": {"queries": len(queries), "gallery_ids_before_merge": len(gallery)}}
    sources_by_image = dict.fromkeys(gallery, "CIRR")

    merit_hashes: dict[str, str] = {}
    for source in external_sources:
        manifest_name, namespace = ("images.json", "fashioniq") if source == fashion else ("train_images.json", "merit")
        manifest = read_json(source / manifest_name)
        source_queries = read_json(source / "train_queries.json")
        source_gallery = read_json(source / "train_gallery.json")
        if source == fashion and args.fashion_gallery_size is not None:
            source_gallery = select_fashion_gallery(
                source_queries, source_gallery, read_json(source / "top30_by_query.json"), args.fashion_gallery_size
            )
        if namespace == "merit":
            DatasetSplitGuard.assert_no_eval_overlap(source.name, manifest)
            for raw_id, item in manifest.items():
                fingerprint = item["pixel_sha256"]
                if raw_id in held_ids or fingerprint in held_pixels:
                    raise ValueError(f"MERIT alias overlaps evaluation: {source.name}/{raw_id}")
                if merit_hashes.setdefault(raw_id, fingerprint) != fingerprint:
                    raise ValueError(f"Conflicting MERIT pixels across sources: {raw_id}")
        is_multi = source.name == "merit_multi"
        if is_multi:
            verify_multi(source, source_queries, source_gallery, manifest, held_ids)
        required = set(source_gallery)
        required.update(ref for row in source_queries for ref in row["reference_ids"])
        DatasetSplitGuard.assert_no_eval_overlap(source.name, required)
        aliases: dict[str, str] = {}
        source_hashes: dict[Path, str] = {}
        for raw_id in sorted(required):
            item = manifest[raw_id]
            path = (source / item["path"]).resolve()
            if not path.is_relative_to(source.resolve()) or not path.is_file():
                raise ValueError(f"Missing or invalid train image path: {path}")
            fingerprint = item["pixel_sha256"]
            if raw_id in held_ids or fingerprint in held_pixels:
                raise ValueError(f"Train image overlaps evaluation: {source.name}/{raw_id}")
            if item.get("original_split", "train") != "train":
                raise ValueError(f"Unexpected split for image: {source.name}/{raw_id}")
            image_id = pixel_ids.setdefault(fingerprint, f"{namespace}:{item.get('canonical_id', raw_id)}")
            if image_hashes.setdefault(image_id, fingerprint) != fingerprint:
                raise ValueError(f"Conflicting pixels for canonical image ID: {image_id}")
            if source_hashes.setdefault(path, fingerprint) != fingerprint:
                raise ValueError(f"Conflicting manifest hashes for {path}")
            aliases[raw_id] = image_id
            images.setdefault(image_id, path)
            sources_by_image.setdefault(image_id, source.name)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for (path, expected), actual in zip(source_hashes.items(), pool.map(pixel_hash, source_hashes), strict=True):
                if actual != expected:
                    raise ValueError(f"Image differs from input manifest: {path}")
        if namespace != "merit" or not args.include_merit_multi:
            for raw_id in source_gallery:
                image_id = aliases[raw_id]
                gallery[image_id] = images[image_id]
        for row in source_queries:
            references = [aliases[ref] for ref in row["reference_ids"]]
            positives = {aliases[ref] for ref in row.get("gallery_positive_ids", row["positive_ids"])}
            negatives = {aliases[ref] for ref in row.get("gallery_hard_negative_ids", row["hard_negative_ids"])}
            if row["original_split"] != ("test" if is_multi else "train") or not references or not positives:
                raise ValueError(f"Invalid train annotation: {row['query_id']}")
            queries.append({
                "query_id": row["query_id"], "base_query_id": row["query_id"],
                "source": row["source"], "source_manifest": source.name, "original_split": row["original_split"],
                "pair_id": row["pair_id"], "domain": row["category"], "category": row["category"],
                "reference_ids": references, "modification_text": row["caption"],
                "positive_ids": sorted(positives), "hard_negative_ids": sorted(negatives - positives - set(references)),
                "released_reference_ids": row["reference_ids"], "released_positive_ids": row["positive_ids"],
                "released_hard_negative_ids": row["hard_negative_ids"], "other_gallery_relevance": "unjudged",
            })
        source_counts[source.name] = {"queries": len(source_queries), "gallery_ids_before_merge": len(source_gallery)}
        print(f"Checked {len(source_queries)} {source.name} train queries", flush=True)

    if len({row["query_id"] for row in queries}) != len(queries):
        raise ValueError("Duplicate query IDs in the merged train set")
    if args.include_merit_multi:
        # Build the union after resolving aliases and removing query-local label conflicts.
        merit_rows = [q for q in queries if q["source"] == "MERIT"]
        merit_gallery = {i for q in merit_rows for i in (*q["positive_ids"], *q["hard_negative_ids"])}
        gallery.update((i, images[i]) for i in sorted(merit_gallery))
    if args.fashion_gallery_size is not None:
        fashion_count = sum(sources_by_image[i] == fashion.name for i in gallery)
        if fashion_count != args.fashion_gallery_size:
            raise ValueError(f"Expected {args.fashion_gallery_size} FashionIQ images after merge, got {fashion_count}")
    DatasetSplitGuard.assert_no_eval_overlap("CIRR augmented train", images)
    reference_ids = set()
    for row in queries:
        refs = row["reference_ids"]
        reference_ids.update(refs)
        if not gallery.keys() >= set(row["positive_ids"] + row["hard_negative_ids"]):
            raise ValueError(f"Missing gallery label for {row['query_id']}")
        if any(ref not in gallery for ref in refs):
            row["reference_paths"] = [relative_path(images[ref], args.output) for ref in refs]

    corpus = [{
        "image_id": image_id, "image_path": relative_path(path, args.output),
        "metadata": {"source": sources_by_image[image_id]},
    } for image_id, path in gallery.items()]
    summary = {
        "split": "train", "query_count": len(queries), "gallery_count": len(gallery),
        "reference_id_count": len(reference_ids), "reference_only_count": len(reference_ids - gallery.keys()),
        "queries_by_source": dict(Counter(row["source"] for row in queries)), "input_counts": source_counts,
        "queries_with_positive_also_a_reference": [
            row["query_id"] for row in queries if set(row["positive_ids"]).intersection(row["reference_ids"])
        ],
        "cirr_train_images_sharing_pixels_with_official_cirr_val_or_test1": cirr_overlap,
        "external_images_checked_against_eval": True,
    }
    if args.include_merit_multi:
        multi_rows = [q for q in merit_rows if q["source_manifest"] == "merit_multi"]
        multi_pos = {i for q in multi_rows for i in q["positive_ids"]}
        multi_neg = {i for q in multi_rows for i in q["hard_negative_ids"]}
        summary["merit"] = {
            "gallery": len(merit_gallery),
            "reference_only": len({i for q in merit_rows for i in q["reference_ids"]} - merit_gallery),
            "positives": sum(len(q["positive_ids"]) for q in merit_rows),
            "hard_negatives": sum(len(q["hard_negative_ids"]) for q in merit_rows),
            "multi_queries": len(multi_rows),
            "multi_positives": sum(len(q["positive_ids"]) for q in multi_rows),
            "multi_hard_negatives": sum(len(q["hard_negative_ids"]) for q in multi_rows),
            "multi_dual_role_images": len(multi_pos & multi_neg),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "corpus_train.json", corpus)
    write_json(args.output / "queries_train.json", queries)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
