"""Prepare a local CIR training supplement from the public OACIRR Fashion val split."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from scripts.merge_external_cir_train import read_json, write_json
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard

SOURCE = Path("data/external_cir/sources/oacirr_fashion_val")
OUTPUT = Path("data/external_cir/oacirr_fashion_val_220")
MODEL_CACHE = Path("artifacts/oacirr_fashion_220/hf")
EVAL = Path("data/cir_split_1212_val")
REVISION = "f5d03b25219d65db18f902ffa0ae924d874d91cf"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
ARCHIVE_HASH = "a0f161c41e0edbb5b32452167f28008111f59c8edd7fb4fb988d436747e6047a"


def digest(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()


def load_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def evaluation_overlap(fingerprints: dict[str, tuple[tuple[int, int], str]], root: Path) -> set[str]:
    # Use only registered/public evaluation paths to exclude exact duplicate pixels.
    by_size: dict[tuple[int, int], set[str]] = defaultdict(set)
    for size, fingerprint in fingerprints.values():
        by_size[size].add(fingerprint)
    paths: set[str] = set()
    for path, split in [(root, "val"), (Path("data/CIRR"), "val"), (Path("data/CIRR"), "test1")]:
        dataset = CIRRDataset(path, split=split)
        paths.update(row.image_path for row in dataset.corpus)
        paths.update(path for row in dataset.queries for path in row.reference_paths)

    def find_overlap(path: str) -> str | None:
        with Image.open(path) as img:
            if img.size not in by_size and img.size[::-1] not in by_size:
                return None
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            fingerprint = digest(rgb)
            return fingerprint if fingerprint in by_size[rgb.size] else None

    with ThreadPoolExecutor(max_workers=12) as pool:
        return {value for value in pool.map(find_overlap, sorted(paths)) if value is not None}


def source_shortlist(row: dict) -> list[str]:
    return list(dict.fromkeys(
        image_id for image_id in row["target_subset_vitL"]
        if image_id not in {row["reference"], row["target"]}
    ))


def select_queries(rows: list[dict], gallery: dict[str, str], keep: set[str],
                   count: int, seed: int) -> list[tuple[int, dict]]:
    candidates = list(enumerate(rows))
    Random(seed).shuffle(candidates)
    groups: dict[str, deque] = defaultdict(deque)
    repeats: dict[str, deque] = defaultdict(deque)
    used_text: set[tuple[str, str]] = set()
    pairs: set[tuple[str, str]] = set()
    for index, row in candidates:
        ref, target = row["reference"], row["target"]
        key = (ref, " ".join(row["modification_text_mllm"].casefold().split()))
        negatives = source_shortlist(row)
        if len(negatives) != 9 or key in used_text or not {ref, target, *negatives} <= keep:
            continue
        used_text.add(key)
        pair = (ref, target)
        queue = repeats if pair in pairs else groups
        queue[Path(gallery[target]).parent.name].append((index, row))
        pairs.add(pair)
    selected = []
    for cohort in (groups, repeats):
        while any(cohort.values()):
            for group in cohort.values():
                if group:
                    selected.append(group.popleft())
                    if len(selected) == count:
                        return selected
    raise ValueError(f"Only {len(selected)} usable OACIRR queries")


def embed(source_zip: ZipFile, gallery: dict[str, str], image_ids: list[str],
          output: Path) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov2-small", revision=DINO_REVISION, cache_dir=MODEL_CACHE, local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        "facebook/dinov2-small", revision=DINO_REVISION, cache_dir=MODEL_CACHE,
        local_files_only=True, dtype=dtype,
    ).to(device).eval()
    print(f"DINOv2 embeddings on {device}, {sum(p.numel() for p in model.parameters())} params", flush=True)
    batches = []
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(image_ids), 48):
            ids = image_ids[start:start + 48]
            images = list(pool.map(lambda i: load_image(source_zip.read(gallery[i])), ids))
            inputs = processor(images, return_tensors="pt")
            pixels = inputs["pixel_values"].to(device=device, dtype=dtype)
            cls = model(pixel_values=pixels).last_hidden_state[:, 0].float()
            batches.append(torch.nn.functional.normalize(cls).cpu().numpy())
            if start % 960 == 0:
                print(f"Embedded {min(start + len(ids), len(image_ids))}/{len(image_ids)}", flush=True)
    features = np.concatenate(batches)
    np.savez_compressed(output, ids=np.array(image_ids), features=features)
    return features


def validate_source(source: Path) -> tuple[dict[str, str], list[dict]]:
    DatasetSplitGuard.assert_trainable("OACIRR Fashion", source)
    with (source / "val.zip").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("OACIRR Fashion val archive differs from the pinned source")
    rows = read_json(source / "caption_full.val.json")
    gallery = {image_id: path.removeprefix("./")
               for image_id, path in read_json(source / "split.val.json").items()}
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion raw image IDs", gallery)
    return gallery, rows


def prepare(source: Path, output: Path, eval_root: Path, count: int, size: int, seed: int) -> None:
    started = perf_counter()
    DatasetSplitGuard.assert_trainable("OACIRR Fashion supplement", output)
    gallery, annotations = validate_source(source)
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(source / "val.zip") as archive:
        def fingerprint(image_id: str) -> tuple[tuple[int, int], str]:
            image = load_image(archive.read(gallery[image_id]))
            return image.size, digest(image)

        with ThreadPoolExecutor(max_workers=8) as pool:
            fingerprints = dict(zip(gallery, pool.map(fingerprint, gallery), strict=True))
        excluded = evaluation_overlap(fingerprints, eval_root)
        canonical: dict[str, str] = {}
        # Prefer labeled source images over distractor aliases.
        for image_id in sorted(gallery, key=lambda i: ("/candidate_expansion/" in gallery[i], i)):
            code = fingerprints[image_id][1]
            if code not in excluded:
                canonical.setdefault(code, image_id)
        keep = set(canonical.values())
        picked = select_queries(annotations, gallery, keep, count, seed)
        queries = []
        used_ids: set[str] = set()
        for row_index, row in picked:
            query_id = f"oacirr:fashion:val:{row_index:04d}"
            ref, target = row["reference"], row["target"]
            negatives = source_shortlist(row)
            used_ids.update((ref, target, *negatives))
            queries.append({
                "query_id": query_id, "base_query_id": query_id,
                "source": "OACIRR Fashion", "original_split": "val",
                "domain": "fashion", "category": row["object_category"],
                "reference_ids": [ref], "original_positive_ids": [target],
                "source_hard_negative_ids": negatives,
                "modification_text": row["modification_text_mllm"],
                "reference_bounding_box": row["reference_bounding_box"],
                "target_bounding_box": row["target_bounding_box"],
                "source_row_index": row_index,
            })
        outside = sorted(i for i in keep if "/candidate_expansion/" in gallery[i])
        image_ids = sorted(used_ids) + outside
        output_cache = MODEL_CACHE.parent / "dino_features.npz"
        output_cache.parent.mkdir(parents=True, exist_ok=True)
        features = None
        if output_cache.exists():
            with np.load(output_cache) as cached:
                if list(cached["ids"]) == image_ids:
                    features = cached["features"]
        if features is None:
            features = embed(archive, gallery, image_ids, output_cache)
        indexes = {image_id: i for i, image_id in enumerate(image_ids)}
        targets = [indexes[q["original_positive_ids"][0]] for q in queries]
        scores = features[targets] @ features[len(used_ids):].T
        order = np.argsort(-scores, axis=1, kind="stable")
        for row, ranking in zip(queries, order, strict=True):
            row["top4_outside_ids"] = [outside[j] for j in ranking[:4]]
        selected = used_ids | {i for q in queries for i in q["top4_outside_ids"]}
        if len(selected) > size or len(image_ids) < size:
            raise ValueError("Requested gallery size incompatible with the selected labels")
        for column in order.T:
            for index in column:
                if len(selected) < size:
                    selected.add(outside[index])
            if len(selected) == size:
                break
        kept = output / "images"
        kept.mkdir(exist_ok=True)
        corpus = []
        to_id = {i: f"oacirr:fashion:val:{i}" for i in selected}
        for image_id in sorted(selected):
            filename = f"{image_id}.jpg"
            (kept / filename).write_bytes(archive.read(gallery[image_id]))
            corpus.append({
                "image_id": to_id[image_id], "image_path": f"images/{filename}",
                "metadata": {
                    "source": "OACIRR Fashion", "upstream": "DeepFashion2",
                    "source_path": gallery[image_id], "source_id": image_id,
                    "pixel_sha256": fingerprints[image_id][1],
                },
            })
        for row in queries:
            for key in ("reference_ids", "original_positive_ids", "source_hard_negative_ids",
                        "top4_outside_ids"):
                row[key] = [to_id[i] for i in row[key]]
            row["group_members"] = list(dict.fromkeys(
                row["original_positive_ids"] + row["source_hard_negative_ids"] + row["top4_outside_ids"]
            ))
            row["positive_ids"] = row["original_positive_ids"]
            row["hard_negative_ids"] = row["source_hard_negative_ids"]
        DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion supplement", to_id.values())
        write_json(output / "corpus_train.json", corpus)
        write_json(output / "queries_source_protocol.json", queries)
        (output / "LICENSE_OACIRR").write_bytes((source / "LICENSE").read_bytes())
        write_json(output / "summary.json", {
            "source_revision": REVISION, "source_archive_sha256": ARCHIVE_HASH, "original_split": "val",
            "dino_revision": DINO_REVISION, "selection_seed": seed, "queries": len(queries),
            "images": len(corpus), "unique_pixel_hashes": len({r["metadata"]["pixel_sha256"] for r in corpus}),
            "source_instance_negative_pairs": sum(len(r["source_hard_negative_ids"]) for r in queries),
            "top4_candidate_pairs": sum(len(r["top4_outside_ids"]) for r in queries),
            "excluded_public_eval_pixel_hashes": len(excluded),
            "source_seconds": round(perf_counter() - started, 3),
        })
    print((output / "summary.json").read_text(encoding="utf-8"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--eval-root", type=Path, default=EVAL)
    parser.add_argument("--queries", type=int, default=220)
    parser.add_argument("--images", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    prepare(args.source, args.output, args.eval_root, args.queries, args.images, args.seed)


if __name__ == "__main__":
    main()
