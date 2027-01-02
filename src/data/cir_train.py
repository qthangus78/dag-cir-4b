"""Reader of data/cir/train, the only place that training labels are read from.

`queries_train.json`   one row per query with every known label.
`corpus_train.json`    the photos named by those labels.
`teacher_8b.jsonl`     S1 order and 8B scores per query.
`excluded_queries.json` queries whose reference or target is a validation photo. Never train on them.

Add new labels to the rows of this folder. A version that needs fewer labels filters the rows it reads here. It
never opens another label file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.schemas import DatasetSplitGuard

Row = dict[str, Any]
FOLDER = Path(__file__).resolve().parents[2] / "data/cir/train"


def load_queries(folder: Path = FOLDER) -> list[Row]:
    DatasetSplitGuard.assert_trainable("CIR train", folder)
    rows = json.loads((folder / "queries_train.json").read_bytes())
    if len({r["query_id"] for r in rows}) != len(rows) or not all(r["train_eligible"] for r in rows):
        raise ValueError(f"Repeated or excluded query in {folder}")
    DatasetSplitGuard.assert_no_eval_overlap("CIR train", {i for r in rows for i in (*r["reference_ids"], *r["positive_ids"])})
    return rows


def load_corpus(folder: Path = FOLDER) -> dict[str, Path]:
    """Every labelled photo and where it lies on this machine."""
    DatasetSplitGuard.assert_trainable("CIR train", folder)
    corpus = {c["image_id"]: folder / c["image_path"] for c in json.loads((folder / "corpus_train.json").read_bytes())}
    DatasetSplitGuard.assert_no_eval_overlap("CIR train", corpus.keys())
    return corpus


def load_teacher(folder: Path = FOLDER) -> dict[str, Row]:
    DatasetSplitGuard.assert_trainable("CIR train", folder)
    with (folder / "teacher_8b.jsonl").open(encoding="utf-8") as stream:
        return {r["query_id"]: r for r in map(json.loads, stream)}


def undisputed(row: Row) -> Row:
    """The row without the labels that the 8B contradicts and that nobody has reviewed."""
    drop = set(row["disputed_ids"])
    return row | {k: [i for i in row[k] if i not in drop] for k in ("positive_ids", "hard_negative_ids")}
