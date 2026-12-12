"""Hand-off files exchanged between the team's pipeline stages (schema v1).

Spec: `docs/handoff/handoff-schemas.md`. Four JSONL files, one record per line:

- shortlist  (retrieval -> verifier, gate):  one `ShortlistEntry` per query
- conditions (condition splitter -> verifier): one `ConditionSet` per query
- verifier   (verifier -> gate / evaluation):  one `VerifierScore` per (query, candidate)
- labels     (dev annotators -> evaluation):   one `DevLabel` per query

Every file has a sibling `<file>.meta.json` (see `write_meta`). Readers validate
each record, so a malformed hand-off fails loudly at the boundary instead of
silently skewing a metric.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

SCHEMA_VERSION = "v1"
METHODS = ("A0", "A1", "A2")
ROUTES = ("composed", "branches")
CONDITION_STATUSES = ("ok", "ambiguous")
CONDITION_SOURCES = ("auto", "gold")
SCORINGS = ("holistic", "per_condition")
LABEL_SPLITS = ("tune", "holdout")


class HandoffError(ValueError):
    """A hand-off record violates the shared schema."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise HandoffError(msg)


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _prob(x: Any) -> bool:
    return _finite(x) and 0.0 <= float(x) <= 1.0


# ---------------------------------------------------------------- shortlist --
@dataclass(slots=True)
class ShortlistCandidate:
    id: str
    rank: int
    cosine: float
    rrf: float | None = None
    max_ref_sim: float | None = None  # max cosine to a reference image (clone penalty)


@dataclass(slots=True)
class ShortlistEntry:
    pool_id: str
    query_id: str
    reference_ids: list[str]
    modification_text: str
    gallery_id: str
    method: str
    route: str
    config_id: str
    candidates: list[ShortlistCandidate]
    retrieval_ms: float | None = None
    branch_ranks: dict[str, list[int | None]] | None = None  # A1/A2 only, see spec
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ShortlistEntry:
        d = dict(d)
        d["candidates"] = [ShortlistCandidate(**c) for c in d.get("candidates", [])]
        return cls(**d)

    def validate(self) -> None:
        where = f"shortlist {self.pool_id}/{self.query_id}"
        _require(self.schema_version == SCHEMA_VERSION, f"{where}: schema_version {self.schema_version!r}")
        _require(bool(self.pool_id) and bool(self.query_id), f"{where}: empty pool_id/query_id")
        _require(self.method in METHODS, f"{where}: method {self.method!r} not in {METHODS}")
        _require(self.route in ROUTES, f"{where}: route {self.route!r} not in {ROUTES}")
        _require(self.method != "A0" or self.route == "composed", f"{where}: A0 must use route 'composed'")
        _require(len(self.candidates) <= 50, f"{where}: more than 50 candidates")
        ids = [c.id for c in self.candidates]
        _require(len(set(ids)) == len(ids), f"{where}: duplicate candidate ids")
        _require(not set(ids) & set(self.reference_ids), f"{where}: a reference image is a candidate")
        _require(
            [c.rank for c in self.candidates] == list(range(1, len(ids) + 1)),
            f"{where}: ranks must be 1..n in list order",
        )
        for c in self.candidates:
            _require(_finite(c.cosine), f"{where}: cosine of {c.id} is not finite")
            _require(c.rrf is None or _finite(c.rrf), f"{where}: rrf of {c.id} is not finite")
            _require(
                c.max_ref_sim is None or _finite(c.max_ref_sim), f"{where}: max_ref_sim of {c.id}"
            )
        if self.method == "A0":
            _require(all(c.rrf is None for c in self.candidates), f"{where}: A0 has no rrf")


# --------------------------------------------------------------- conditions --
@dataclass(slots=True)
class Condition:
    cond_id: str
    reference_id: str | None
    text: str
    required: bool
    negated: bool


@dataclass(slots=True)
class ConditionSet:
    query_id: str
    status: str
    source: str
    splitter_config_id: str
    conditions: list[Condition] = field(default_factory=list)
    ambiguous_reason: str | None = None
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConditionSet:
        d = dict(d)
        d["conditions"] = [Condition(**c) for c in d.get("conditions", [])]
        return cls(**d)

    @property
    def conditions_ref(self) -> str:
        return f"{self.splitter_config_id}/{self.source}"

    def validate(self, reference_ids: list[str] | None = None) -> None:
        where = f"conditions {self.query_id}"
        _require(self.schema_version == SCHEMA_VERSION, f"{where}: schema_version {self.schema_version!r}")
        _require(self.status in CONDITION_STATUSES, f"{where}: status {self.status!r}")
        _require(self.source in CONDITION_SOURCES, f"{where}: source {self.source!r}")
        if self.status == "ambiguous":
            _require(not self.conditions, f"{where}: an ambiguous query lists no conditions")
            _require(bool(self.ambiguous_reason), f"{where}: ambiguous without ambiguous_reason")
            return
        _require(bool(self.conditions), f"{where}: status 'ok' needs at least one condition")
        _require(any(c.required for c in self.conditions), f"{where}: no required condition")
        ids = [c.cond_id for c in self.conditions]
        _require(len(set(ids)) == len(ids), f"{where}: duplicate cond_id")
        for c in self.conditions:
            _require(bool(c.text.strip()), f"{where}: empty text in {c.cond_id}")
            _require(isinstance(c.required, bool) and isinstance(c.negated, bool), f"{where}: flags must be bool")
            if reference_ids is not None and c.reference_id is not None:
                _require(
                    c.reference_id in reference_ids,
                    f"{where}: {c.cond_id} points to {c.reference_id!r}, not a reference of the query",
                )


def ambiguous(query_id: str, reason: str, splitter_config_id: str = "none") -> ConditionSet:
    """Placeholder for a query without usable conditions: scored holistically."""
    return ConditionSet(
        query_id=query_id,
        status="ambiguous",
        source="auto",
        splitter_config_id=splitter_config_id,
        ambiguous_reason=reason,
    )


# ----------------------------------------------------------------- verifier --
@dataclass(slots=True)
class VerifierScore:
    batch_id: str
    pool_id: str
    query_id: str
    candidate_id: str
    stage1_rank: int
    scoring: str
    score: float
    model: str
    config_id: str
    n_calls: int
    score_ms: float
    fallback: bool = False                       # query scored holistically (ambiguous)
    holistic_score: float | None = None
    condition_scores: dict[str, float] | None = None  # cond_id -> P(satisfied), negation applied
    uncertain_conds: list[str] = field(default_factory=list)
    aggregation: str | None = None
    conditions_ref: str | None = None
    model_fallback: bool = False                 # a debug stand-in replaced the real model
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VerifierScore:
        return cls(**d)

    @property
    def reuse_key(self) -> tuple[str, str, str, str | None, str]:
        return (self.query_id, self.candidate_id, self.scoring, self.conditions_ref, self.config_id)

    def validate(self) -> None:
        where = f"verifier {self.batch_id}/{self.query_id}/{self.candidate_id}"
        _require(self.schema_version == SCHEMA_VERSION, f"{where}: schema_version {self.schema_version!r}")
        _require(self.scoring in SCORINGS, f"{where}: scoring {self.scoring!r}")
        _require(_prob(self.score), f"{where}: score {self.score!r} not in [0, 1]")
        _require(self.stage1_rank >= 1, f"{where}: stage1_rank must be >= 1")
        _require(self.n_calls >= 1 and _finite(self.score_ms), f"{where}: n_calls / score_ms")
        if self.holistic_score is not None:
            _require(_prob(self.holistic_score), f"{where}: holistic_score not in [0, 1]")
        if self.scoring == "holistic":
            _require(self.condition_scores is None, f"{where}: holistic rows carry no condition_scores")
        elif self.fallback:
            _require(self.condition_scores is None, f"{where}: a fallback row carries no condition_scores")
        else:
            _require(bool(self.condition_scores), f"{where}: per_condition row without condition_scores")
            _require(all(_prob(v) for v in self.condition_scores.values()), f"{where}: condition score")
            _require(bool(self.aggregation), f"{where}: per_condition row without aggregation")
            _require(set(self.uncertain_conds) <= set(self.condition_scores), f"{where}: uncertain_conds")


# ------------------------------------------------------------------- labels --
@dataclass(slots=True)
class NearMiss:
    id: str
    violation: str                    # e.g. "only_A", "only_B", "negation", "other"
    violated_cond_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DevLabel:
    query_id: str
    split: str
    group_id: str
    positive_ids: list[str]
    near_misses: list[NearMiss] = field(default_factory=list)
    hard_negative_ids: list[str] = field(default_factory=list)
    gold_conditions: ConditionSet | None = None
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DevLabel:
        d = dict(d)
        d["near_misses"] = [NearMiss(**n) for n in d.get("near_misses", [])]
        if d.get("gold_conditions") is not None:
            d["gold_conditions"] = ConditionSet.from_dict(d["gold_conditions"])
        return cls(**d)

    def validate(self) -> None:
        where = f"labels {self.query_id}"
        _require(self.schema_version == SCHEMA_VERSION, f"{where}: schema_version {self.schema_version!r}")
        _require(self.split in LABEL_SPLITS, f"{where}: split {self.split!r}")
        _require(bool(self.group_id), f"{where}: empty group_id")
        _require(bool(self.positive_ids), f"{where}: no positive_ids")
        near = {n.id for n in self.near_misses}
        _require(not near & set(self.positive_ids), f"{where}: an image is both positive and near miss")
        if self.gold_conditions is not None:
            _require(self.gold_conditions.source == "gold", f"{where}: gold_conditions.source must be 'gold'")
            self.gold_conditions.validate()


# ---------------------------------------------------------------------- I/O --
T = TypeVar("T", ShortlistEntry, ConditionSet, VerifierScore, DevLabel)


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if line.strip():
                try:
                    yield lineno, json.loads(line)
                except ValueError as exc:
                    raise HandoffError(f"{path}:{lineno}: invalid JSON ({exc})") from exc


def read_records(path: str | Path, factory: Callable[[dict[str, Any]], T]) -> list[T]:
    out: list[T] = []
    for lineno, raw in _iter_jsonl(Path(path)):
        try:
            rec = factory(raw)
        except TypeError as exc:
            raise HandoffError(f"{path}:{lineno}: wrong fields ({exc})") from exc
        try:
            rec.validate()
        except HandoffError as exc:
            raise HandoffError(f"{path}:{lineno}: {exc}") from exc
        out.append(rec)
    return out


def read_shortlist(path: str | Path) -> dict[str, ShortlistEntry]:
    entries = read_records(path, ShortlistEntry.from_dict)
    pools = {e.pool_id for e in entries}
    _require(len(pools) <= 1, f"{path}: one file must hold exactly one pool_id, found {sorted(pools)}")
    by_qid = {e.query_id: e for e in entries}
    _require(len(by_qid) == len(entries), f"{path}: duplicate query_id")
    return by_qid


def read_conditions(
    path: str | Path, shortlist: dict[str, ShortlistEntry] | None = None
) -> dict[str, ConditionSet]:
    sets = read_records(path, ConditionSet.from_dict)
    by_qid = {c.query_id: c for c in sets}
    _require(len(by_qid) == len(sets), f"{path}: duplicate query_id")
    if shortlist is not None:
        for qid, cs in by_qid.items():
            if qid in shortlist:
                cs.validate(shortlist[qid].reference_ids)
    return by_qid


def read_verifier(paths: Iterable[str | Path]) -> list[VerifierScore]:
    rows: list[VerifierScore] = []
    for p in paths:
        rows.extend(read_records(p, VerifierScore.from_dict))
    seen: set[tuple[Any, ...]] = set()
    for r in rows:
        key = (r.pool_id, *r.reuse_key)
        _require(key not in seen, f"duplicate verifier row {key}")
        seen.add(key)
    return rows


def read_labels(path: str | Path) -> dict[str, DevLabel]:
    labels = read_records(path, DevLabel.from_dict)
    by_qid = {lab.query_id: lab for lab in labels}
    _require(len(by_qid) == len(labels), f"{path}: duplicate query_id")
    groups: dict[str, set[str]] = {}
    for lab in labels:
        groups.setdefault(lab.group_id, set()).add(lab.split)
    leaking = sorted(g for g, splits in groups.items() if len(splits) > 1)
    _require(not leaking, f"{path}: groups in both tune and holdout: {leaking[:5]}")
    return by_qid


def to_json_line(rec: Any) -> str:
    return json.dumps(asdict(rec), ensure_ascii=False) + "\n"


def write_records(path: str | Path, records: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            rec.validate()
            fh.write(to_json_line(rec))
            n += 1
    return n


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_path(path: str | Path) -> Path:
    return Path(f"{path}.meta.json")


def write_meta(path: str | Path, n_records: int, **fields: Any) -> Path:
    """Sidecar meta; `sha256` binds it to the file's exact bytes."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "file": Path(path).name,
        "n_records": n_records,
        "sha256": file_sha256(path),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **fields,
    }
    mp = meta_path(path)
    mp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return mp


def check_meta(path: str | Path) -> dict[str, Any]:
    """Refuse a file whose meta is missing or whose bytes changed after the meta was written."""
    mp = meta_path(path)
    _require(mp.exists(), f"{path}: missing {mp.name}")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    _require(meta.get("sha256") == file_sha256(path), f"{path}: content differs from {mp.name}")
    return meta


def guard_tuning_paths(name: str, paths: Iterable[str | Path | None]) -> None:
    """DR-02 layers 1-2 on every input of a run whose results select a configuration.

    Call BEFORE reading any of the files. Raises PinPointTrainingViolationError.
    """
    from src.data.schemas import DatasetSplitGuard

    for path in paths:
        if path is not None:
            DatasetSplitGuard.assert_trainable(name, path)


def shortlist_image_ids(shortlist: dict[str, ShortlistEntry]) -> set[str]:
    return {i for e in shortlist.values() for i in (*e.reference_ids, *(c.id for c in e.candidates))}


def guard_tuning_images(name: str, image_ids: Iterable[str]) -> None:
    """DR-02 layer 3: refuse images registered as evaluation-only (PinPoint)."""
    from src.data.schemas import DatasetSplitGuard

    DatasetSplitGuard.assert_no_eval_overlap(name, image_ids)


def manifest_id(query_ids: Iterable[str]) -> str:
    """Order-independent hash of a locked query list."""
    blob = "\n".join(sorted(query_ids)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
