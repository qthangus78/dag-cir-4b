"""Review OACIRR candidate relevance with Qwen running in local Transformers."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

from scripts.import_oacirr_fashion import MODEL_CACHE, OUTPUT
from scripts.merge_external_cir_train import read_json, relative_path, write_json
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard

MODEL = "Qwen/Qwen3.5-0.8B"
LABELS = ("positive", "negative", "uncertain")
THRESHOLDS = (0.82, 0.72, 0.0)


def preview(path: Path, tile: int) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (tile - 4, tile - 20))


def panel(ref: Image.Image, candidate: Path, tile: int) -> Image.Image:
    image = Image.new("RGB", (tile * 2, tile), "#e9e9e9")
    drawer = ImageDraw.Draw(image)
    for index, (name, thumb) in enumerate((("REFERENCE", ref), ("CANDIDATE", preview(candidate, tile)))):
        x = index * tile
        drawer.text((x + 6, 3), name, fill="black")
        image.paste(thumb, (x + (tile - thumb.width) // 2, 18))
    return image


class QwenJudge:
    def __init__(self, revision: str, batch_size: int) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        kwargs = {"revision": revision, "cache_dir": MODEL_CACHE, "local_files_only": True}
        self.processor = AutoProcessor.from_pretrained(MODEL, **kwargs)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, dtype=dtype, **kwargs,
        ).to(self.device).eval()
        self.answers = [self.processor.tokenizer.encode(s, add_special_tokens=False)[0] for s in "ABC"]
        if len(set(self.answers)) != len(LABELS):
            raise ValueError("Qwen answer tokens must be distinct")
        print(f"Qwen on {self.device}, {sum(p.numel() for p in self.model.parameters())} params", flush=True)

    def score(self, text: str, category: str, images: list[Path], tile: int) -> list[list[float]]:
        prompt = (
            "In this image search, compare the right candidate to the left reference. "
            f"Focus on the {category}. Apply the request: {text}\n"
            "A: The candidate clearly satisfies every requested change and preserves the relevant "
            "unchanged attributes. Physical product identity is not required.\n"
            "B: The candidate clearly contradicts at least one requested change or retained attribute.\n"
            "C: The match is ambiguous or a necessary detail cannot be verified.\n"
            "Start your answer with exactly one letter: A, B or C."
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        template = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        reference = preview(images[0], tile)
        candidates = images[1:]
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(candidates), self.batch_size):
                panels = [panel(reference, p, tile) for p in candidates[start:start + self.batch_size]]
                inputs = self.processor(text=[template] * len(panels), images=panels,
                                        padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits
                values = logits[:, -1, self.answers].float()
                scores.extend(self.torch.softmax(values, dim=-1).cpu().tolist())
        if not all(math.isfinite(value) for row in scores for value in row):
            raise ValueError("Nonfinite Qwen option score")
        return scores


def judge(root: Path, max_queries: int | None, tile: int, revision: str, batch_size: int) -> None:
    DatasetSplitGuard.assert_trainable("OACIRR Fashion supplement", root)
    images_root = (root / "images").resolve()
    corpus = {row["image_id"]: (root / row["image_path"]).resolve()
              for row in read_json(root / "corpus_train.json")}
    if any(path.parent != images_root for path in corpus.values()):
        raise ValueError("All images must be in the local OACIRR supplement")
    DatasetSplitGuard.assert_trainable("OACIRR Fashion images", images_root)
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion supplement", corpus)
    DatasetSplitGuard.assert_no_eval_overlap("OACIRR Fashion image paths", map(str, corpus.values()))
    rows = read_json(root / "queries_source_protocol.json")
    checkpoint = root / "qwen_reviews.jsonl"
    previous = {}
    if checkpoint.exists():
        previous = {record["query_id"]: record for record in
                    map(json.loads, checkpoint.read_text(encoding="utf-8").splitlines())}
    expected = {row["query_id"] for row in rows}
    if previous.keys() - expected:
        raise ValueError("Review checkpoint contains queries outside the selected data")
    model = None
    with checkpoint.open("a", encoding="utf-8", buffering=1) as stream:
        for index, row in enumerate(rows[:max_queries], 1):
            qid = row["query_id"]
            group = row["group_members"]
            if qid in previous:
                if (list(previous[qid]["labels"]) != group or previous[qid]["model_revision"] != revision
                        or previous[qid]["tile"] != tile):
                    raise ValueError(f"Review checkpoint mismatch for {qid}")
                continue
            path_ids = row["reference_ids"] + group
            images = [corpus[i] for i in path_ids]
            if model is None:
                model = QwenJudge(revision, batch_size)
            started = perf_counter()
            scores = model.score(row["modification_text"], row["category"], images, tile)
            labels = []
            for values in scores:
                best = max(range(len(values)), key=values.__getitem__)
                labels.append(LABELS[best] if values[best] >= THRESHOLDS[best] else "uncertain")
            seconds = perf_counter() - started
            record = {
                "query_id": qid, "labels": dict(zip(group, labels, strict=True)),
                "option_scores": dict(zip(group, scores, strict=True)), "model": MODEL,
                "model_revision": revision, "tile": tile, "elapsed_seconds": round(seconds, 3),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            previous[qid] = record
            if index <= 6 or index % 10 == 0:
                print(index, qid, Counter(labels), f"{seconds:.2f}s", flush=True)
    if set(previous) != expected:
        return
    finalize(root, rows, previous)


def finalize(root: Path, rows: list[dict], reviews: dict[str, dict]) -> None:
    totals: Counter = Counter()
    negatives_per_query: Counter = Counter()
    accepted_path = root / "confirmed_top4_positives.json"
    accepted = read_json(accepted_path) if accepted_path.is_file() else {}
    if accepted.keys() - {row["query_id"] for row in rows}:
        raise ValueError("Extra-positive approvals contain an unknown query")
    for row in rows:
        labels = reviews[row["query_id"]]["labels"]
        original = row["original_positive_ids"]
        source_negatives = row["source_hard_negative_ids"]
        outside = row["top4_outside_ids"]
        positives = list(dict.fromkeys(accepted.get(row["query_id"], [])))
        if not set(positives) <= set(outside):
            raise ValueError(f"Approved positive outside review shortlist: {row['query_id']}")
        # Qwen reviews are diagnostic. The source protocol explicitly requires instance identity.
        row["positive_ids"] = original + positives
        row["hard_negative_ids"] = source_negatives
        row["unjudged_ids"] = [i for i in outside if i not in positives]
        row["qwen_proposed_positive_ids"] = [i for i in outside if labels[i] == "positive"]
        row["confirmed_extra_positive_ids"] = positives
        negatives_per_query[len(source_negatives)] += 1
        totals.update({f"calibration_{labels[original[0]]}": 1, "queries_multiple_positives": bool(positives)})
        for name, image_ids in (("source", source_negatives), ("top4", outside)):
            totals.update(f"{name}_{labels[i]}" for i in image_ids)
    write_json(root / "queries_train.json", rows)
    dataset = CIRRDataset(root, split="train", for_training=True)
    if len(dataset.qrels) != len(rows) or not all(Path(i.image_path).is_file() for i in dataset.corpus):
        raise ValueError("OACIRR train manifest validation failed")
    summary = read_json(root / "summary.json")
    direct_review_path = root / "direct_review_summary.json"
    if direct_review_path.is_file():
        summary["direct_review"] = read_json(direct_review_path)
    summary.update({
        "qwen_model": MODEL, "qwen_revision": next(iter(reviews.values()))["model_revision"],
        "qwen_option_thresholds": dict(zip(LABELS, THRESHOLDS, strict=True)),
        "qwen_review_usage": "diagnostic_only",
        "negative_label_policy": "nine published instance-level distractors per query",
        "top4_candidate_pairs": sum(len(row["top4_outside_ids"]) for row in rows),
        "top4_unjudged_pairs": sum(len(row["unjudged_ids"]) for row in rows),
        "confirmed_extra_positive_pairs": sum(len(row["confirmed_extra_positive_ids"]) for row in rows),
        "review_counts": dict(sorted(totals.items())),
        "hard_negatives_per_query": dict(sorted(negatives_per_query.items())),
        "qwen_total_seconds": round(sum(row["elapsed_seconds"] for row in reviews.values()), 3),
        "json_queries": len(dataset.qrels),
        "valid_for_submission": False,
    })
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def merge(root: Path, base: Path, destination: Path) -> None:
    for path in (root, base, destination):
        DatasetSplitGuard.assert_trainable("CIR training data with OACIRR Fashion", path)
    summary = read_json(root / "summary.json")
    sources = [base, root]
    corpus = []
    queries = []
    for source in sources:
        for row in read_json(source / "corpus_train.json"):
            row["image_path"] = relative_path(source / row["image_path"], destination)
            corpus.append(row)
        for row in read_json(source / "queries_train.json"):
            if row.get("reference_paths") is not None:
                row["reference_paths"] = [
                    relative_path(source / path, destination) for path in row["reference_paths"]
                ]
            queries.append(row)
    image_ids = {row["image_id"] for row in corpus}
    if len(image_ids) != len(corpus) or len({row["query_id"] for row in queries}) != len(queries):
        raise ValueError("Duplicate source IDs during OACIRR merge")
    DatasetSplitGuard.assert_no_eval_overlap("CIR training data with OACIRR Fashion", image_ids)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "corpus_train.json", corpus)
    write_json(destination / "queries_train.json", queries)
    loaded = CIRRDataset(destination, split="train", for_training=True)
    write_json(destination / "summary.json", {
        "base": str(base), "supplement": str(root),
        "queries": len(loaded.queries), "images": len(loaded.corpus), "oacirr_fashion": summary,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--tile", type=int, default=224)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--batch-size", type=int, default=7)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--merge-base", type=Path)
    parser.add_argument("--merge-output", type=Path)
    args = parser.parse_args()
    if bool(args.merge_base) != bool(args.merge_output):
        parser.error("--merge-base and --merge-output must be provided together")
    judge(args.root, args.max_queries, args.tile, args.revision, args.batch_size)
    if args.merge_base:
        merge(args.root, args.merge_base, args.merge_output)


if __name__ == "__main__":
    main()
