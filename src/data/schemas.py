"""Core data schemas and anti-leakage guardrails for Composed Image Retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable
import warnings

_REPO_ROOT = Path(__file__).resolve().parents[2]


class PinPointTrainingViolationError(RuntimeError):
    """Raised if any code path attempts to train or fine-tune on PinPoint."""


class EvalRegistryError(RuntimeError):
    """The registry of evaluation-only image IDs exists but cannot be read."""


class DatasetSplitGuard:
    """Enforces CS419 competition rule: PinPoint MUST NEVER be used for training.

    Three independent layers, so renaming or copying the data does not bypass it:

    1. Name/path tokens: checked on the given path AND its fully resolved
       target (symlinks / junctions).
    2. Eval-only marker file: `PinPointEvalDataset` drops `EVAL_ONLY_MARKER`
       into its root. The marker travels with the folder when it is renamed or
       copied, and is searched for in the training dir, its ancestors and its
       direct children.
    3. Content fingerprint: `PinPointEvalDataset` registers hashed corpus image
       IDs in a local registry. Training loaders call `assert_no_eval_overlap`
       with their own corpus IDs, which catches PinPoint images re-packaged
       under a different folder structure. One shared image is enough to stop.
       A damaged registry stops the run, and a missing or tiny one only warns,
       because Kaggle and fresh clones have no PinPoint registry.
    """

    FORBIDDEN_TRAIN_TOKENS = ("pinpoint", "private_test", "pinterest_pinpoint")
    EVAL_ONLY_MARKER = ".cs419_eval_only"
    REGISTRY_ENV_VAR = "CS419_EVAL_REGISTRY"
    DEFAULT_REGISTRY = _REPO_ROOT / ".cs419" / "eval_only_registry.json"
    MAX_OVERLAP = 0
    # PinPoint registers about 110,000 images and the demo 22, so a registry below
    # this size does not hold PinPoint and cannot detect its images.
    MIN_REGISTRY_SIZE = 100_000

    # ---- Layer 1 + 2: called before any training data is read ----------------
    @classmethod
    def assert_trainable(cls, dataset_name: str, data_path: str | Path) -> None:
        given = Path(data_path)
        resolved = given.resolve()
        combined = f"{dataset_name} {given.as_posix()} {resolved.as_posix()}".lower()
        for token in cls.FORBIDDEN_TRAIN_TOKENS:
            if token in combined:
                raise PinPointTrainingViolationError(
                    f"STRICT RULE VIOLATION: Attempted to train/fine-tune on '{dataset_name}' "
                    f"({data_path}). CS419 rules strictly prohibit training on PinPoint!"
                )

        marker = cls._find_marker(resolved)
        if marker is not None:
            raise PinPointTrainingViolationError(
                f"STRICT RULE VIOLATION: '{data_path}' contains an evaluation-only "
                f"dataset (marker found at '{marker}'). Training on it is prohibited."
            )

    @classmethod
    def _find_marker(cls, root: Path) -> Path | None:
        candidates = [root, *root.parents]
        if root.is_dir():
            try:
                candidates.extend(p for p in root.iterdir() if p.is_dir())
            except OSError:
                pass
        for folder in candidates:
            marker = folder / cls.EVAL_ONLY_MARKER
            if marker.is_file():
                return marker
        return None

    # ---- Registration (called by evaluation-only loaders) ---------------------
    @classmethod
    def registry_path(cls) -> Path:
        override = os.environ.get(cls.REGISTRY_ENV_VAR)
        return Path(override) if override else cls.DEFAULT_REGISTRY

    @staticmethod
    def _fingerprint(image_id: str) -> str:
        # Normalize "images/abc.JPG", "source:abc" and "abc" to the same key.
        key = Path(str(image_id).replace("\\", "/")).stem.rsplit(":", 1)[-1].strip().lower()
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def register_eval_only(cls, root_dir: str | Path, image_ids: Iterable[str]) -> None:
        """Marks `root_dir` as evaluation-only and records its corpus fingerprint."""
        root = Path(root_dir)
        try:
            (root / cls.EVAL_ONLY_MARKER).write_text(
                "CS419: evaluation-only dataset (PinPoint private test). "
                "Training or fine-tuning on this data is prohibited.\n",
                encoding="utf-8",
            )
        except OSError:
            pass  # read-only media: layers 1 and 3 still apply

        reg_path = cls.registry_path()
        registry = cls._load_registry(reg_path)
        merged = registry | {cls._fingerprint(i) for i in image_ids}
        if merged == registry:
            return
        # Replace in one step: an interrupted write must not damage the registry.
        partial = reg_path.with_name(f"{reg_path.name}.{os.getpid()}.tmp")
        try:
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(sorted(merged)), encoding="utf-8")
            os.replace(partial, reg_path)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            print(f"[DatasetSplitGuard] Could not write registry {reg_path}: {exc}")

    @classmethod
    def _load_registry(cls, reg_path: Path) -> set[str]:
        if not reg_path.is_file():
            return set()
        try:
            entries = json.loads(reg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvalRegistryError(cls._damaged(reg_path)) from exc
        if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
            raise EvalRegistryError(cls._damaged(reg_path))
        return set(entries)

    @staticmethod
    def _damaged(reg_path: Path) -> str:
        return (
            f"The evaluation-only registry '{reg_path}' is damaged. Delete it and register "
            f"PinPoint again: python -m src.data.pinpoint_dataset <pinpoint_root>"
        )

    # ---- Layer 3: called after a training corpus is loaded --------------------
    @classmethod
    def assert_no_eval_overlap(cls, dataset_name: str, image_ids: Iterable[str]) -> None:
        reg_path = cls.registry_path()
        registry = cls._load_registry(reg_path)
        if len(registry) < cls.MIN_REGISTRY_SIZE:
            warnings.warn(
                f"The evaluation-only registry '{reg_path}' holds {len(registry)} image IDs, too "
                f"few to contain PinPoint, so PinPoint images in '{dataset_name}' may go unnoticed. "
                f"Register it: python -m src.data.pinpoint_dataset <pinpoint_root>",
                RuntimeWarning,
                stacklevel=2,
            )
        overlap = len({cls._fingerprint(i) for i in image_ids} & registry)
        if overlap > cls.MAX_OVERLAP:
            raise PinPointTrainingViolationError(
                f"STRICT RULE VIOLATION: training corpus '{dataset_name}' shares {overlap} "
                f"image IDs with a registered evaluation-only dataset (limit {cls.MAX_OVERLAP}). "
                f"Training on PinPoint images is prohibited."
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
    gate_reason: str | None = None  # why Stage 2 reranked `reranked_count` candidates


@dataclass(slots=True)
class RelevanceJudgment:
    """Ground-truth annotations for evaluation (positives + explicit hard negatives)."""

    query_id: str
    positive_ids: set[str]
    hard_negative_ids: set[str] = field(default_factory=set)
    base_query_id: str | None = None
