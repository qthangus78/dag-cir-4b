"""Append the 152-query i-CIR sample to the 1,060-query Visual500 validation set.

Images stay where they are: the merged manifests point at the files of both sources.
The result only selects checkpoints and is never training data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.schemas import DatasetSplitGuard

MANIFESTS = ("corpus_val.json", "queries_val.json")


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def merge(visual: Path, icir: Path) -> dict[str, Any]:
    """Returns the merged corpus, queries and summary, with i-CIR paths relative to a sibling folder."""
    corpus, queries = (read(visual / name) for name in MANIFESTS)
    new_corpus, new_queries = (read(icir / name) for name in MANIFESTS)
    for row in new_corpus:
        row["image_path"] = f"../{icir.name}/{row['image_path']}"
        row["metadata"]["source"] = "i-CIR"
    for row in new_queries:
        row["reference_paths"] = [f"../{icir.name}/{path}" for path in row["reference_paths"]]
        row.update(source="i-CIR", train_eligible=False, valid_for_submission=False)
    corpus += new_corpus
    queries += new_queries

    gallery = {row["image_id"] for row in corpus}
    if len(gallery) != len(corpus) or len({row["query_id"] for row in queries}) != len(queries):
        raise ValueError("The two validation sets share image or query IDs")
    if any(not set(row["positive_ids"]) <= gallery for row in queries):
        raise ValueError("A positive image is missing from the merged gallery")
    references = {image_id for row in queries for image_id in row["reference_ids"]}
    summary = {
        "query_count": len(queries),
        "gallery_count": len(corpus),
        "reference_only_count": len(references - gallery),
        "query_counts_by_source": dict(Counter(row["source"] for row in queries)),
        "train_eligible": False,
        "valid_for_submission": False,
        "source_manifest_sha256": {
            label: {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in MANIFESTS}
            for label, root in (("Visual500", visual), ("i-CIR", icir))
        },
        "icir": read(icir / "summary.json"),
    }
    return {"corpus_val": corpus, "queries_val": queries, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", type=Path, default=ROOT / "data/cir_split_1060_val")
    parser.add_argument("--icir", type=Path, default=ROOT / "data/icir_eval_1000")
    parser.add_argument("--output", type=Path, default=ROOT / "data/cir_split_1212_val")
    args = parser.parse_args()
    visual, icir, output = (path.resolve() for path in (args.visual, args.icir, args.output))
    if not visual.parent == icir.parent == output.parent:
        parser.error("--visual, --icir and --output must be sibling folders, image paths are relative")
    if output.exists():
        parser.error(f"{output} already exists")

    merged = merge(visual, icir)
    image_ids = [row["image_id"] for row in merged["corpus_val"]]
    image_ids += [image_id for row in merged["queries_val"] for image_id in row["reference_ids"]]
    DatasetSplitGuard.assert_no_eval_overlap("Visual500 + i-CIR validation", image_ids)
    with TemporaryDirectory(dir=output.parent) as tmp:
        package = Path(tmp) / output.name
        package.mkdir()
        (package / DatasetSplitGuard.EVAL_ONLY_MARKER).write_text(
            "CIR Visual500 + i-CIR validation. Evaluation only.\n", encoding="utf-8"
        )
        for name, value in merged.items():
            # Experiments lock the SHA-256 of these files with Windows line endings.
            (package / f"{name}.json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
            )
        package.rename(output)
    print(f"Wrote {output}: {len(merged['queries_val'])} queries, {len(merged['corpus_val'])} gallery images")


if __name__ == "__main__":
    main()
