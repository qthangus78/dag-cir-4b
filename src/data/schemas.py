"""Core data schemas and anti-leakage guardrails for Composed Image Retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class PinPointTrainingViolationError(RuntimeError):
    """Raised if any code path attempts to train or fine-tune on PinPoint."""


class DatasetSplitGuard:
    """Enforces CS419 competition rule: PinPoint MUST NEVER be used for training."""

    FORBIDDEN_TRAIN_TOKENS = ("pinpoint", "private_test", "pinterest_pinpoint")

    @classmethod
    def assert_trainable(cls, dataset_name: str, data_path: str | Path) -> None:
        combined = f"{dataset_name} {Path(data_path).as_posix()}".lower()
        for token in cls.FORBIDDEN_TRAIN_TOKENS:
            if token in combined:
                raise PinPointTrainingViolationError(
                    f"STRICT RULE VIOLATION: Attempted to train/fine-tune on '{dataset_name}' "
                    f"({data_path}). CS419 rules strictly prohibit training on PinPoint!"
                )


@dataclass(slots=True)
class CorpusItem:
    """Single candidate image in the searchable gallery/corpus."""

    image_id: str
    image_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CIRQuery:
    """Composed query supporting BOTH single-image and multi-image reference inputs."""

    query_id: str
    reference_ids: list[str]
    reference_paths: list[str]
    modification_text: str
    base_query_id: str | None = None  # Used for PinPoint paraphrase sensitivity tracking
    domain: str | None = None
    group_members: list[str] = field(default_factory=list)  # CIRR hard-negative subset

    @property
    def is_multi_image(self) -> bool:
        return len(self.reference_paths) > 1


@dataclass(slots=True)
class RetrievalCandidate:
    """Scored candidate image returned by the retrieval pipeline."""

    image_id: str
    final_score: float
    stage1_score: float
    rerank_score: float | None = None
    clone_penalty: float = 0.0


@dataclass(slots=True)
class QueryPrediction:
    """Final ranked prediction for a single CIRQuery (1 <= K <= 50)."""

    query_id: str
    ranked_image_ids: list[str]
    candidates: list[RetrievalCandidate] = field(default_factory=list)
    reranked_count: int = 0
    latency_ms: float = 0.0


@dataclass(slots=True)
class RelevanceJudgment:
    """Ground-truth annotations for evaluation (positives + explicit hard negatives)."""

    query_id: str
    positive_ids: set[str]
    hard_negative_ids: set[str] = field(default_factory=set)
    base_query_id: str | None = None
