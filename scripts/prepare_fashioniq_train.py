"""Add the released FashionIQ val sample to a separate local LoRA train snapshot."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from lora_data import Guard, Row, check_row, read, save, sha
from lora_v10_plan import settings, weighted_row
from src.data.cirr_dataset import CIRRDataset

DATA = ROOT / "data"
BASE = DATA / "cirr_distill_visual500_oacirr_query_aware_train"
OUTPUT = DATA / "cirr_distill_visual500_oacirr_fashioniq500_train"
FASHION = DATA / "external_cir/fashion_bge"
VALIDATION = DATA / "cir_split_1212_val"
LABEL_ROOT = ROOT / "artifacts/kaggle/external-cir/source32-retry-merit"
SIDECAR = ROOT / "artifacts/kaggle/cir-reranker-lora/v8/labels.json"
CAPTIONS = ROOT / "configs/fashioniq_caption_rewrites.json"
SOURCE = "FashionIQ"
PREFIX = "fashioniq:"
EXPECTED = {"CIRR": 28225, "MERIT": 1737, SOURCE: 500, "M-FashionIQ": 470, "LaSCo": 104, "CIRCO": 69,
            "OACIRR Fashion": 220}


def candidate_labels(shards: list[Path], queries: dict[str, Row]) -> dict[str, list[Row]]:
    labels: dict[str, list[Row]] = defaultdict(list)
    checked: set[str] = set()
    for path in shards:
        Guard.assert_trainable("Offline FashionIQ teacher", path)
        with ZipFile(path) as archive:
            cohort = set()
            for row in map(json.loads, archive.open("query_conditions.jsonl")):
                key = row["query_id"]
                if key not in queries:
                    continue
                query = queries[key]
                if (row["split"] != query["original_split"] or row["source"] != SOURCE or row["fallback_mode"]
                        or row["modification"] != query["qwen32b_label_caption"]
                        or row["reference_ids"] != query["reference_ids"] or key in checked):
                    raise ValueError(f"Teacher query mismatch: {key}")
                checked.add(key)
                cohort.add(key)
            for row in map(json.loads, archive.open("final_labels.jsonl")):
                key = row["query_id"]
                if key in queries:
                    if (key not in cohort or row["split"] != queries[key]["original_split"] or row["source"] != SOURCE
                            or row["fallback_mode"] or (row["dataset_label"] == "positive"
                                                       and row["candidate_id"] not in queries[key]["target_hard"])):
                        raise ValueError(f"Teacher label mismatch: {key}")
                    labels[key].append(row)
    if checked != queries.keys() or labels.keys() != queries.keys():
        raise ValueError("The saved teacher run does not cover all reviewed queries")
    return labels


def supplement_positives(query: Row, labels: list[Row], gallery: set[str], pixels: dict[str, str],
                         val_pixels: set[str]) -> None:
    seen = val_pixels | {pixels[i] for i in query["reference_ids"] + query["target_hard"]}
    positives = []
    for row in labels:
        image = row["candidate_id"]
        if row["visual_label"] == "positive" and image in gallery and pixels[image] not in seen:
            positives.append(image)
            seen.add(pixels[image])
    query.update(positive_ids=sorted(query["target_hard"] + positives), qwen32b_positive=sorted(positives))


def negatives_for(query: Row, labels: list[Row], gallery: set[str], pixels: dict[str, str],
                  val_pixels: set[str], reviewed: set[str]) -> list[str]:
    known = set(query["reference_ids"] + query["positive_ids"])
    seen = val_pixels | {pixels[i] for i in known if i in pixels}
    negatives = []
    for row in labels:
        image = row["candidate_id"]
        flagged = row["manual_review"] or row["exclude_from_negative"] or row["anchor_conflict"]
        if (row["visual_label"] in {"negative", "hard_negative"} and image in gallery
                and image not in known and pixels[image] not in seen and (not flagged or image in reviewed)):
            negatives.append(image)
            seen.add(pixels[image])
    return negatives


def main() -> None:
    for path in (BASE, FASHION, LABEL_ROOT, SIDECAR, CAPTIONS, OUTPUT):
        Guard.assert_trainable("FashionIQ supplement", path)
    if OUTPUT.resolve().parent != DATA.resolve():
        raise ValueError("The training snapshot must be a direct child of the data directory")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    train_file = BASE / "queries_train.json"
    val_file = VALIDATION / "queries_val.json"
    source_file = FASHION / "val_queries.json"
    meta = read(SIDECAR)
    if sha(train_file) != meta["merged"]:
        raise ValueError("The V8 manifest differs from its supervision sidecar")

    queries = read(train_file)
    caption_review = read(CAPTIONS)
    rewrites = caption_review["rewrites"]
    alignments = caption_review["v8_alignments"]
    reviewed_negatives = caption_review["visually_confirmed_negatives"]
    v8_fashion = {row["query_id"]: row for row in queries if row["source"] == SOURCE}
    if not alignments.keys() <= v8_fashion.keys():
        raise ValueError("Reviewed FashionIQ alignments are outside the V8 training split")
    for key, review in alignments.items():
        if review["rewritten"] != v8_fashion[key]["modification_text"]:
            raise ValueError(f"Reviewed V8 caption changed: {key}")
        v8_fashion[key]["qwen32b_label_caption"] = review["original"]
    corpus = {row["image_id"]: row for row in read(BASE / "corpus_train.json")}
    val = read(val_file)
    val_gallery = {row["image_id"] for row in read(VALIDATION / "corpus_val.json")}
    val_labeled = {i for row in val for field in ("reference_ids", "positive_ids", "hard_negative_ids")
                   for i in row[field]}
    blocked = val_gallery | val_labeled
    paths = {PREFIX + i: item for i, item in read(FASHION / "images.json").items()}
    pixels = {image: item["pixel_sha256"] for image, item in paths.items()}
    blocked_pixels = {pixels[i] for i in blocked if i in pixels}
    val_labeled_pixels = {pixels[i] for i in val_labeled if i in pixels}
    additions = {}
    for row in read(source_file):
        if row["source"] != SOURCE:
            continue
        key = row["query_id"]
        rewrite = rewrites[key]
        refs = [PREFIX + i for i in row["reference_ids"]]
        gt = [PREFIX + i for i in row["positive_ids"]]
        if (row["original_split"] != "val" or key in additions or len(refs) != 1 or len(gt) != 1
                or rewrite["original"] != row["caption"] or rewrite["rewritten"] == rewrite["original"]
                or any(i in blocked or pixels[i] in blocked_pixels for i in refs + gt)):
            raise ValueError(f"Unexpected split or validation image: {key}")
        for image in refs + gt:
            if not (FASHION / paths[image]["path"]).is_file():
                raise FileNotFoundError(paths[image]["path"])
        corpus.setdefault(gt[0], dict(image_id=gt[0], image_path="../external_cir/fashion_bge/" + paths[gt[0]]["path"],
                                     metadata=dict(source="fashion_bge", original_split="val")))
        additions[key] = dict(query_id=key, base_query_id=key, source=SOURCE, source_manifest="fashion_bge",
                              original_split="val", pair_id=row["pair_id"], domain=row["category"],
                              category=row["category"], reference_ids=refs,
                              reference_paths=["../external_cir/fashion_bge/" + paths[refs[0]]["path"]],
                              modification_text=rewrite["rewritten"], qwen32b_label_caption=row["caption"],
                              target_hard=gt, other_gallery_relevance="unjudged",
                              train_eligible=True, valid_for_submission=False)
    if (len(additions) != 120 or rewrites.keys() != additions.keys() or not reviewed_negatives.keys() <= additions.keys()
            or additions.keys() & {r["query_id"] for r in queries + val}):
        raise ValueError("The FashionIQ supplement must have 120 distinct held-out source queries")

    shards = sorted(LABEL_ROOT.glob("*/*/output/external-retry.zip"))
    labels = candidate_labels(shards, {**additions, **{key: v8_fashion[key] for key in alignments}})
    gallery = corpus.keys() & pixels.keys()
    extra_images: set[str] = set()
    for key in alignments:
        row = v8_fashion[key]
        neg = negatives_for(row, labels[key], gallery, pixels, val_labeled_pixels, set())
        row.update(hard_negative_ids=sorted(neg), qwen32b_negative_ids=sorted(neg))
    for key, row in additions.items():
        reuse = rewrites[key]["reuse_teacher"]
        row.update(positive_ids=row["target_hard"], qwen32b_positive=[])
        reviewed = set(reviewed_negatives.get(key, []))
        if reuse:
            supplement_positives(row, labels[key], gallery, pixels, val_labeled_pixels)
        eligible = labels[key] if reuse else [label for label in labels[key] if label["candidate_id"] in reviewed]
        neg = negatives_for(row, eligible, gallery, pixels, val_labeled_pixels, reviewed)
        if not neg:
            extra_pool = {label["candidate_id"] for label in eligible
                          if label["candidate_id"] in paths
                          and (FASHION / paths[label["candidate_id"]]["path"]).is_file()}
            neg = negatives_for(row, eligible, gallery | extra_pool, pixels, val_labeled_pixels, reviewed)
            extra_images.update(set(neg) - gallery)
        if not reviewed <= set(neg):
            raise ValueError(f"A visually confirmed candidate failed the training checks: {key}")
        row.update(hard_negative_ids=sorted(neg), qwen32b_negative_ids=sorted(neg))
    for image in sorted(extra_images):
        item = paths[image]
        corpus[image] = dict(image_id=image, image_path="../external_cir/fashion_bge/" + item["path"],
                             metadata=dict(source="fashion_bge", original_split=item["original_split"]))
    queries.extend(additions.values())
    Guard.assert_no_eval_overlap("FashionIQ supplement corpus", corpus)
    Guard.assert_no_eval_overlap("FashionIQ supplement references", [i for r in additions.values() for i in r["reference_ids"]])

    cfg = settings()
    counts = Counter(r["source"] for r in queries)
    if counts != EXPECTED:
        raise ValueError(f"Unexpected train cohort: {counts}")
    rows = {r["query_id"]: weighted_row(r, set(meta["ignore"].get(r["query_id"], [])), cfg) for r in queries}

    with TemporaryDirectory(prefix=".prepare_fashioniq_train_", dir=DATA) as work:
        snapshot = Path(work)
        save(snapshot / "queries_train.json", queries)
        save(snapshot / "corpus_train.json", list(corpus.values()))
        dataset = CIRRDataset(snapshot, split="train", for_training=True)
        image_paths = {item.image_id: item.image_path for item in dataset.corpus}
        if any(not Path(path).is_file() for path in set(image_paths.values()) |
               {path for q in dataset.queries for path in q.reference_paths}):
            raise ValueError("The merged snapshot refers to missing images")
        for query in dataset.queries:
            row = rows[query.query_id]
            rel = dataset.qrels[query.query_id]
            check_row(row, query, row["source"], image_paths, rel.positive_ids, rel.hard_negative_ids)
        summary = dict(query_count=len(rows), gallery_count=len(corpus), by_source=dict(counts),
                       added_query_ids=sorted(additions), source_split="FashionIQ val",
                       validation_query_manifest_sha256=sha(val_file), base_query_manifest_sha256=sha(train_file),
                       base_corpus_manifest_sha256=sha(BASE / "corpus_train.json"), base_sidecar_sha256=sha(SIDECAR),
                       query_manifest_sha256=sha(snapshot / "queries_train.json"),
                       corpus_manifest_sha256=sha(snapshot / "corpus_train.json"),
                       source_query_manifest_sha256=sha(source_file), caption_review_sha256=sha(CAPTIONS),
                       teacher_files={str(p.relative_to(ROOT)): sha(p) for p in shards},
                       added_teacher_positive_pairs=sum(len(r["qwen32b_positive"]) for r in additions.values()),
                       added_teacher_negative_pairs=sum(len(r["qwen32b_negative_ids"]) for r in additions.values()),
                       added_queries_with_teacher_positives=sum(bool(r["qwen32b_positive"]) for r in additions.values()),
                       added_queries_with_teacher_negatives=sum(bool(r["qwen32b_negative_ids"]) for r in additions.values()),
                       v8_teacher_negative_pairs=sum(len(r.get("qwen32b_negative_ids", [])) for r in v8_fashion.values()),
                       v8_queries_with_teacher_negatives=sum(bool(r.get("qwen32b_negative_ids")) for r in v8_fashion.values()),
                       extra_candidate_images=len(extra_images),
                       fashioniq_negative_weight=cfg["negative_weight"][SOURCE], valid_for_submission=False)
        save(snapshot / "summary.json", summary)
        snapshot.rename(OUTPUT)
    print({key: value for key, value in summary.items() if key != "added_query_ids" and not key.endswith("_sha256") and key != "teacher_files"})


if __name__ == "__main__":
    main()
