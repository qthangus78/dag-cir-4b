"""Conditions of a query, passed from the condition splitter to the verifier and its replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "v1"
CONDITION_STATUSES = ("ok", "ambiguous")
CONDITION_SOURCES = ("auto", "gold")


class HandoffError(ValueError):
    """A hand-off record violates the shared schema."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise HandoffError(msg)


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
