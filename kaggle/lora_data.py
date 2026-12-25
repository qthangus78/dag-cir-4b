"""Shared data validation and manifest utilities for decoder LoRA."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.data.schemas import CIRQuery, DatasetSplitGuard as Guard

Row = dict[str, Any]
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def save(path: Path, data: Any) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def check_row(row: dict[str, Any], query: CIRQuery, source: str, paths: dict[str, str],
              positives: set[str], negatives: set[str]) -> None:
    pos, neg = row["positive_ids"], row["hard_negative_ids"]
    ids = pos + neg
    if (source != row["source"] or not pos or not set(pos) <= positives or not set(neg) <= negatives
            or len(ids) != len(set(ids)) or not set(ids) <= paths.keys()
            or set(ids).intersection(query.reference_ids)
            or set(query.reference_paths).intersection(paths[i] for i in ids)):
        raise ValueError(f"Invalid labels or candidate IDs in {query.query_id}")
