"""Build an offline distillation dataset, per-source views and a MERIT rewrite kit."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.schemas import DatasetSplitGuard

Row = dict[str, Any]
DATA = ROOT / "data/cirr_augmented_multi"
REWRITES = ROOT / "data/external_cir/merit_rewrites.json"
DISTILL = ROOT / "data/cirr_distill"
REVIEW = ROOT / "outputs/cir_review"
CIRR = ROOT / "artifacts/cirr_review_dedup/proposals.jsonl"
HARD = ROOT / "artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/verified-output-v1"
HYBRID = (ROOT / "artifacts/kaggle/cirr-candidate-judge/hybrid-top8/verified-output"
          / "phuc/v2/cirr_candidate_judge/hybrid/phuc/proposals.jsonl")
OLD_CORPUS = ROOT / "data/cirr_augmented/corpus_train.json"
RETRY = ROOT / "artifacts/kaggle/external-cir/source32-retry-merit"
SOURCES = {"CIRR": "cirr", "FashionIQ": "fashioniq", "M-FashionIQ": "mfashioniq", "MERIT": "merit"}
PRODUCT = re.compile(r"<Product (\d+)>\s*<image>\s*(.*?)\s*</Product \1>", re.S)
FLAGS = {"train_eligible": False, "valid_for_submission": False}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(rows: Iterable[Row]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)


def apply_rewrites(rows: list[Row], edits: dict[str, Row]) -> dict[str, Row]:
    """Keep original text for teacher checks and use edited text in training views."""
    originals = {}
    seen = set()
    for row in rows:
        key = row["query_id"]
        original = row
        if key in edits:
            edit = edits[key]
            text = edit["rewritten_text"]
            refs = row["reference_ids"]
            if (row["source"] != "MERIT" or key in seen or refs != edit["reference_ids"]
                    or row["modification_text"] not in (edit["original_text"], text)
                    or re.findall(r"\[REF\d+\]", text) != [f"[REF{i+1}]" for i in range(len(refs))]):
                raise ValueError(f"Invalid MERIT rewrite: {key}")
            original = dict(row, modification_text=edit["original_text"])
            row["modification_text"] = text
            seen.add(key)
        originals[row["base_query_id"]] = original
    if seen != set(edits):
        raise ValueError("Unmatched MERIT rewrite IDs")
    return originals


def rewrite_row(query: Row) -> Row:
    text = query.get("original_text", query["modification_text"])
    refs = query["reference_ids"]
    matches = list(PRODUCT.finditer(text))
    if not refs or [int(m[1]) for m in matches] != list(range(1, len(refs) + 1)):
        raise ValueError(f"Check product order for {query['query_id']}")
    return {
        "query_id": query["query_id"], "category": query["category"],
        "reference_ids": refs, "original_text": text,
        "text_to_rewrite": PRODUCT.sub(lambda m: f"[REF{m[1]}]", text),
        "rewritten_text": query["modification_text"] if text != query["modification_text"] else "",
    }


def write_kit(merit: list[Row], path: Path) -> None:
    groups: dict[str, list[Row]] = defaultdict(list)
    for query in merit:
        groups[query["source_manifest"]].append(rewrite_row(query))
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", (
            "MERIT | CS419 | English copyediting only | Offline review only\n"
            "Source: https://huggingface.co/datasets/WeiChow/merit (Apache-2.0)\n"
            "One JSON object per line. The three files are disjoint. Only the selected training pool is included.\n"
            "merit_multi comes from the public test split after filtering out locked evaluation cohorts.\n"
            "Use text_to_rewrite. Return JSONL with query_id and rewritten_text. Keep IDs as strings.\n"
            "Rewrite in natural English. Keep each [REFn] exactly once and preserve reference order.\n"
            "[REF1] means reference_ids[0], [REF2] means reference_ids[1], and so on.\n"
            "Preserve the category, attribute-to-reference mapping, comparisons, negations, AND/OR and extra details.\n"
            "Do not infer attributes from embedded product titles or guess colors. Flag ambiguity for review.\n"
            "Example: Find a chair with the color of [REF1] and the material of [REF2], with a wider seat.\n"
            "The original text is for context only. No targets or negatives are included.\n"
            "train_eligible=false, valid_for_submission=false. Use an approved open-weight model offline.\n"
        ))
        for name, rows in groups.items():
            archive.writestr(f"{name}.jsonl", lines(rows))


def image_index(corpus: list[Row], queries: list[Row]) -> dict[str, Path]:
    paths: dict[str, Path] = {}

    def register(image_id: str, value: str) -> None:
        path = (DATA / value).resolve()
        if paths.setdefault(image_id, path) != path:
            raise ValueError(f"Conflicting image paths for {image_id}")

    for item in corpus:
        register(item["image_id"], item["image_path"])
    if len(paths) != len(corpus):
        raise ValueError("Repeated gallery ID")
    gallery = set(paths)
    for q in queries:
        refs = q["reference_ids"]
        if not refs or not q["positive_ids"] or not set(q["positive_ids"] + q["hard_negative_ids"]) <= gallery:
            raise ValueError(f"Missing reference or gallery label for {q['query_id']}")
        if "reference_paths" in q:
            for ref, value in zip(refs, q["reference_paths"], strict=True):
                register(ref, value)
        if not paths.keys() >= set(refs):
            raise ValueError(f"Unresolved reference for {q['query_id']}")
    DatasetSplitGuard.assert_no_eval_overlap("CIR review", paths)
    for parent in {p.parent for p in paths.values()}:
        DatasetSplitGuard.assert_trainable("CIR review", parent)
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def check_query(q: Row, record: Row) -> None:
    if (record["reference_ids"] != q["reference_ids"] or record["modification"] != q["modification_text"]
            or record.get("source", "CIRR") != q["source"]):
        raise ValueError(f"Review query does not match manifest: {q['query_id']}")


def cirr_candidates(record: Row, hybrid: dict[str, Row]) -> Iterable[Row]:
    """Recover each original ID and its own last visual verdict before pixel grouping."""
    for item in [record, *record["duplicates"]]:
        image_id = item["candidate_id"] if item is record else item["id"]
        history = item["judgment_history"]
        verdict = history[-1]["label"] if history else None
        if verdict is None:
            backup = hybrid[item["pair_id"]]
            if (not backup["response_valid"] or backup["candidate_id"] != image_id
                    or backup["query_id"] != record["query_id"]
                    or [backup["reference_id"]] != record["reference_ids"]
                    or backup["modification"] != record["modification"]):
                raise ValueError(f"Hybrid mismatch: {item['pair_id']}")
            verdict = backup["visual_label"]
        yield {"candidate_id": image_id, "visual_label": verdict, "from_hybrid": not history}


def proposals(queries: dict[str, Row], shards: list[Path], hard_shards: list[Path]) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    if digest(HYBRID) != read_json(HYBRID.with_name("manifest.json"))["artifact_hashes"][HYBRID.name]:
        raise ValueError("Hybrid label checksum mismatch")
    with HYBRID.open(encoding="utf-8") as stream:
        hybrid = {r["pair_id"]: r for r in map(json.loads, stream)}
    with CIRR.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            key = record["query_id"]
            q = queries[key]
            check_query(q, record)
            if q["positive_ids"] != [record["official_target_id"]]:
                raise ValueError(f"Official anchor mismatch: {key}")
            grouped[key].extend(cirr_candidates(record, hybrid))
    original = set(grouped)
    if len(original) != 1200 or any(len(v) != 8 for v in grouped.values()) or len(hard_shards) != 6:
        raise ValueError("Expected the 1,200 original shortlists and six hard CIRR shards")
    for shard in hard_shards:
        with ZipFile(shard) as archive:
            for record in map(json.loads, archive.open("proposals.jsonl")):
                key = record["query_id"]
                q = queries[key]
                check_query(q, {**record, "reference_ids": [record["reference_id"]]})
                if key in original or record["is_official_anchor"] != (record["candidate_id"] in q["positive_ids"]):
                    raise ValueError(f"Overlapping cohort or anchor mismatch: {key}")
                grouped[key].append(record)
    fresh = grouped.keys() - original
    if (len(fresh) != 1080 or sum(len(grouped[k]) for k in fresh) != 9085
            or any(sum(r["is_official_anchor"] for r in grouped[k]) != 1 for k in fresh)):
        raise ValueError("Incomplete hard CIRR cohort")
    if len(shards) != 7:
        raise ValueError("Expected all seven external Qwen 32B retry shards")
    for shard in shards:
        with ZipFile(shard) as archive:
            checked = set()
            for record in map(json.loads, archive.open("query_conditions.jsonl")):
                if record["split"] == "train":
                    key = record["query_id"]
                    check_query(queries[key], record)
                    checked.add(key)
            for record in map(json.loads, archive.open("final_labels.jsonl")):
                if record["split"] == "train":
                    key = record["query_id"]
                    q = queries[key]
                    if key not in checked or record["source"] != q["source"] or record["fallback_mode"]:
                        raise ValueError(f"Unverified query: {key}")
                    if record["dataset_label"] == "positive" and record["candidate_id"] not in q["positive_ids"]:
                        raise ValueError(f"External anchor mismatch: {key}")
                    grouped[key].append(record)
    expected = {k for k, q in queries.items() if q["source"] != "CIRR" and q["original_split"] == "train"}
    if {k for k in grouped if queries[k]["source"] != "CIRR"} != expected:
        raise ValueError("External teacher coverage does not match original train cohort")
    for key, candidates in grouped.items():
        if len({r["candidate_id"] for r in candidates}) != len(candidates) or any(
            r["visual_label"] not in {"positive", "negative", "hard_negative", "uncertain"} for r in candidates
        ):
            raise ValueError(f"Duplicate or missing judgment for {key}")
    return grouped


def extend_gallery(corpus: list[Row], grouped: dict[str, list[Row]], previous: list[Row]) -> list[Row]:
    """Append only missing teacher positives from the older train gallery."""
    needed = {r["candidate_id"] for reviews in grouped.values() for r in reviews
              if r["visual_label"] == "positive"} - {r["image_id"] for r in corpus}
    additions = [r for r in previous if r["image_id"] in needed]
    if {r["image_id"] for r in additions} != needed:
        raise ValueError("Unresolved teacher positives in train galleries")
    return corpus + additions


def make_labels(q: Row, reviews: list[Row], gallery: set[str], official: Row | None = None) -> Row:
    source = q["source"]
    refs = set(q["reference_ids"])
    targets = set(q["positive_ids"])
    negatives: set[str] = set()
    if source == "CIRR":
        if (not official or targets != {official["target_hard"]} or q["reference_ids"] != [official["reference"]]
                or q["modification_text"] != official["caption"]):
            raise ValueError(f"CIRR annotation mismatch: {q['query_id']}")
        negatives = set(official["img_set"]["members"])
    elif source == "MERIT":
        negatives = set(q["hard_negative_ids"])
    teacher = {r["candidate_id"] for r in reviews if r["visual_label"] == "positive"}
    overridden = {r["candidate_id"] for r in reviews if r["visual_label"] in {"negative", "hard_negative"}} & targets
    positives = targets | teacher
    negatives -= positives | refs
    if not (positives | negatives) <= gallery:
        raise ValueError(f"Label outside gallery for {q['query_id']}")
    return {
        "query_id": q["query_id"], "source": source,
        "target_hard": sorted(targets), "qwen32b_positive": sorted(teacher),
        "teacher_additions": sorted(teacher - targets), "target_negative_overridden": sorted(overridden),
        "multiple_positive": sorted(positives), "hard_negative": sorted(negatives),
        "qwen32b_reviewed_candidates": len(reviews),
        "hybrid_recovered": [r["candidate_id"] for r in reviews if r.get("from_hybrid")],
        "positive_is_reference": sorted(positives & refs), **FLAGS,
    }


def distill_row(q: Row, labels: Row) -> Row:
    """Map the review labels to the existing CIRRDataset schema."""
    if q["query_id"] != labels["query_id"] or q["source"] != labels["source"]:
        raise ValueError("Query/label mismatch")
    return {
        **q, "positive_ids": labels["multiple_positive"], "hard_negative_ids": labels["hard_negative"],
        "target_hard": labels["target_hard"], "qwen32b_positive": labels["qwen32b_positive"],
        "train_eligible": True, "valid_for_submission": False,
    }


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    DatasetSplitGuard.assert_trainable("CIR review", DATA)
    DatasetSplitGuard.assert_trainable("CIR distillation", DISTILL)
    DatasetSplitGuard.assert_trainable("CIRR train", ROOT / "data/CIRR")
    DatasetSplitGuard.assert_trainable("Earlier train gallery", OLD_CORPUS)
    for path in (CIRR, HYBRID, HARD, RETRY):
        DatasetSplitGuard.assert_trainable("Offline teacher", path)
    corpus = read_json(DATA / "corpus_train.json")
    rows = read_json(DATA / "queries_train.json")
    edits = {}
    if REWRITES.exists():
        DatasetSplitGuard.assert_trainable("MERIT rewrites", REWRITES)
        edits = read_json(REWRITES)
    queries = apply_rewrites(rows, edits)
    if len(queries) != len(rows) or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate query ID")
    original_count = len(corpus)
    DatasetSplitGuard.assert_no_eval_overlap("Original train gallery", [r["image_id"] for r in corpus])
    annotations = {str(r["pairid"]): r for r in read_json(ROOT / "data/CIRR/captions/cap.rc2.train.json")}
    shards = sorted(RETRY.glob("*/*/output/external-retry.zip"))
    hard_shards = sorted(HARD.rglob("cirr-few-shot-checklist-retry-*.zip"))
    grouped = proposals(queries, shards, hard_shards)
    corpus = extend_gallery(corpus, grouped, read_json(OLD_CORPUS))
    paths = image_index(corpus, rows)
    gallery = {item["image_id"] for item in corpus}
    accepted: dict[str, Row] = {}
    if not set(q["source"] for q in rows) <= SOURCES.keys():
        raise ValueError("Unexpected training source")
    summary: Row = {
        **FLAGS, "gallery": len(gallery), "reference_only": len(paths) - len(gallery),
        "queries": len(queries), "gallery_added": len(corpus) - original_count, "sources": {},
    }
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW / "images.jsonl").write_text(lines(
        {"image_id": key, "image_path": Path(os.path.relpath(path, REVIEW)).as_posix(), "in_gallery": key in gallery}
        for key, path in paths.items()
    ), encoding="utf-8")
    for source, name in SOURCES.items():
        subset = [q for q in rows if q["source"] == source]
        labels = [make_labels(q, grouped.get(q["base_query_id"], []), gallery, annotations.get(q["query_id"]))
                  for q in subset]
        for q, label in zip(subset, labels, strict=True):
            accepted[q["query_id"]] = distill_row(q, label)
        summary["sources"][source] = {
            "queries": len(subset), "queries_with_shortlist": sum(bool(r["qwen32b_reviewed_candidates"]) for r in labels),
            "reviewed_pairs": sum(r["qwen32b_reviewed_candidates"] for r in labels),
            "references_per_query": dict(Counter(len(q["reference_ids"]) for q in subset)),
            **{field: sum(len(r[field]) for r in labels) for field in (
                "target_hard", "qwen32b_positive", "multiple_positive", "hard_negative",
                "target_negative_overridden", "teacher_additions", "hybrid_recovered", "positive_is_reference")},
        }
        folder = REVIEW / name
        folder.mkdir(exist_ok=True)
        (folder / "queries.jsonl").write_text(lines(
            {k: q[k] for k in ("query_id", "base_query_id", "source", "original_split",
                                "reference_ids", "modification_text")} for q in subset
        ), encoding="utf-8")
        (folder / "labels.jsonl").write_text(lines(labels), encoding="utf-8")
        if source == "MERIT":
            write_kit([dict(q, original_text=queries[q["base_query_id"]]["modification_text"])
                       for q in subset], REVIEW / "MERIT_queries.zip")
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (REVIEW / "summary.json").write_text(report + "\n", encoding="utf-8")
    # Both manifests are siblings under data/, so their relative image paths are identical.
    DISTILL.mkdir(parents=True, exist_ok=True)
    train = [accepted[q["query_id"]] for q in rows]
    inputs = [DATA / "corpus_train.json", DATA / "queries_train.json",
              ROOT / "data/CIRR/captions/cap.rc2.train.json", CIRR, HYBRID, HYBRID.with_name("manifest.json"),
              OLD_CORPUS, *hard_shards, *shards]
    if edits:
        inputs.append(REWRITES)
    train_summary = {
        "train_eligible": True, "valid_for_submission": False, "purpose": "offline_label_distillation",
        "teacher": "Qwen3-VL-32B-Instruct", "queries": len(train), "gallery": len(gallery),
        "reference_only": len(paths) - len(gallery),
        "positive_pairs": sum(len(q["positive_ids"]) for q in train),
        "teacher_additions": sum(len(q["positive_ids"]) - len(q["target_hard"]) for q in train),
        "hard_negative_pairs": sum(len(q["hard_negative_ids"]) for q in train),
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
    }
    (DISTILL / "corpus_train.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    (DISTILL / "queries_train.json").write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8")
    (DISTILL / "summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    print(report)
    print(json.dumps(train_summary, indent=2))


if __name__ == "__main__":
    main()
