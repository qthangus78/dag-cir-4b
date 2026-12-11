"""Per-condition verification on top of the Stage-2 reranker (H2 of the execution plan).

The holistic reranker asks one question per candidate: does it match the whole
query? A candidate that satisfies only one of two reference-tied requirements
can still look like a good overall match. This module asks one question per
condition instead, each with its own reference image (or none, for a condition
that belongs to no reference, e.g. "no cushion"):

    P_c(i) = P("yes" | instruction_c, [ref image of c], text of c, candidate i)

A negated condition is phrased positively by the splitter ("there is a cushion")
and its satisfaction is 1 - P_c. Phrasing the absence directly is avoided:
yes/no rerankers are unreliable on negated statements.

No new model: the same Qwen3-VL-Reranker-2B weights are reused with two fixed
instruction templates from the config (identical for every query, CR-05). The
condition texts themselves come from the automatic splitter (CR-04).

`aggregate` is model-free, so every aggregation can be replayed offline from the
raw per-condition probabilities stored in the verifier cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

from src.data.handoff import Condition, ConditionSet
from src.models.reranker import CrossModalReranker

CONDITION_INSTRUCTION_WITH_REFERENCE = (
    "Given a reference image and one requirement, judge whether the candidate image "
    "satisfies the requirement with respect to the reference image."
)
CONDITION_INSTRUCTION_GLOBAL = "Judge whether the candidate image satisfies the requirement."
AGGREGATIONS = ("min", "geomean", "mean")
_EPS = 1e-6


@dataclass(slots=True)
class AggregationConfig:
    """How condition satisfactions (and optionally the holistic score) become one score."""

    method: str = "geomean"
    include_holistic: bool = True
    soft_weight: float = 0.5          # weight of a non-required condition (required = 1)
    uncertainty_band: float = 0.1     # |P - 0.5| < band -> condition marked uncertain
    uncertain_floor: float | None = None  # if set, an uncertain condition scores >= floor

    def __post_init__(self) -> None:
        if self.method not in AGGREGATIONS:
            raise ValueError(f"aggregation.method must be one of {AGGREGATIONS}, got {self.method!r}")
        if not (0.0 <= self.soft_weight <= 1.0 and 0.0 <= self.uncertainty_band <= 0.5):
            raise ValueError("soft_weight must be in [0, 1] and uncertainty_band in [0, 0.5].")
        if self.uncertain_floor is not None and not 0.0 <= self.uncertain_floor <= 1.0:
            raise ValueError("uncertain_floor must be null or in [0, 1].")

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> AggregationConfig:
        cfg = dict(cfg or {})
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})

    @property
    def name(self) -> str:
        """Stable label stored in the cache (`aggregation` field)."""
        parts = [self.method, "h" if self.include_holistic else "noh", f"s{self.soft_weight:g}"]
        if self.uncertain_floor is not None:
            parts.append(f"f{self.uncertain_floor:g}")
        return "+".join(parts)


def uncertain_ids(condition_scores: dict[str, float], band: float) -> list[str]:
    """Conditions the verifier could not decide (raw P(yes) close to 0.5)."""
    # Satisfaction of a negated condition is 1 - P, so |s - 0.5| == |P - 0.5|.
    return sorted(c for c, s in condition_scores.items() if abs(s - 0.5) < band)


def aggregate(
    condition_scores: dict[str, float],
    conditions: list[Condition],
    holistic: float | None,
    cfg: AggregationConfig,
) -> float:
    """One score in [0, 1] from satisfactions (negation already applied).

    Weighted over conditions: required = 1, soft = `soft_weight`, holistic = 1
    when included. `min` ignores soft conditions (a soft miss is not a violation).
    """
    unsure = set(uncertain_ids(condition_scores, cfg.uncertainty_band))
    values: list[float] = []
    weights: list[float] = []
    for c in conditions:
        s = float(condition_scores[c.cond_id])
        if cfg.uncertain_floor is not None and c.cond_id in unsure:
            s = max(s, cfg.uncertain_floor)
        w = 1.0 if c.required else cfg.soft_weight
        if cfg.method == "min" and not c.required:
            continue
        if w > 0:
            values.append(s)
            weights.append(w)
    if cfg.include_holistic:
        if holistic is None:
            raise ValueError("include_holistic=True needs the holistic score.")
        values.append(float(holistic))
        weights.append(1.0)
    if not values:
        raise ValueError("Nothing to aggregate: no required condition and no holistic score.")

    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    w = np.asarray(weights, dtype=np.float64)
    if cfg.method == "min":
        out = float(np.min(v))
    elif cfg.method == "mean":
        out = float(np.sum(w * v) / np.sum(w))
    else:
        out = float(math.exp(np.sum(w * np.log(np.maximum(v, _EPS))) / np.sum(w)))
    return min(1.0, max(0.0, out))


def condition_templates(cfg: dict[str, Any]) -> dict[str, str]:
    cs = cfg.get("condition_scoring", {}) or {}
    return {
        "with_reference": str(cs.get("instruction_with_reference", CONDITION_INSTRUCTION_WITH_REFERENCE)),
        "global": str(cs.get("instruction_global", CONDITION_INSTRUCTION_GLOBAL)),
    }


def verifier_fingerprint(cfg: dict[str, Any], scoring: str) -> str:
    """`config_id` of verifier cache rows: everything that shapes the raw probabilities.

    The aggregation is not included: it is replayed offline from the raw scores.
    """
    r = cfg.get("reranker", {})
    payload: dict[str, Any] = {
        k: r.get(k) for k in ("model_name", "dtype", "instruction", "min_pixels", "max_pixels")
    }
    payload["scoring"] = scoring
    if scoring == "per_condition":
        payload["condition_templates"] = condition_templates(cfg)
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ConditionVerifier:
    """Scores candidates holistically and/or per condition with one reranker."""

    def __init__(self, reranker: CrossModalReranker, cfg: dict[str, Any]) -> None:
        self.reranker = reranker
        templates = condition_templates(cfg)
        self.instruction_with_reference = templates["with_reference"]
        self.instruction_global = templates["global"]
        self.aggregation = AggregationConfig.from_cfg(
            (cfg.get("condition_scoring", {}) or {}).get("aggregation")
        )

    def score_holistic(
        self,
        reference_paths: list[str],
        text: str,
        candidate_paths: list[str],
        removed_concepts: list[str] | None = None,
    ) -> np.ndarray:
        return self.reranker.score_candidates(
            reference_paths, text, candidate_paths, removed_concepts=removed_concepts
        )

    def score_conditions(
        self,
        conditions: ConditionSet,
        reference_path_of: dict[str, str],
        candidate_paths: list[str],
    ) -> dict[str, np.ndarray]:
        """cond_id -> satisfaction per candidate (negation applied). One call per condition."""
        if conditions.status != "ok":
            raise ValueError(f"Query {conditions.query_id} is ambiguous: score it holistically.")
        out: dict[str, np.ndarray] = {}
        for c in conditions.conditions:
            if c.reference_id is None:
                refs, instruction = [], self.instruction_global
            else:
                refs, instruction = [reference_path_of[c.reference_id]], self.instruction_with_reference
            p = self.reranker.score_candidates(refs, c.text, candidate_paths, instruction=instruction)
            p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
            out[c.cond_id] = 1.0 - p if c.negated else p
        return out
