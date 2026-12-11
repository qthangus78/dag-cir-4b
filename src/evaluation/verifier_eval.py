"""Model-free evaluation of verifier caches (H2: holistic vs per-condition scoring).

Everything here reads hand-off records (`src/data/handoff.py`) and never loads a
model, so it runs on CPU and can replay any aggregation of the stored raw scores.

- `pairwise_preference`: is a fully correct image scored above a near miss
  (an image that violates exactly one requirement)? Wins, ties and losses.
- `fused_ranking`: the pipeline's own fusion (`fuse_record`) applied to a
  shortlist and a set of verifier scores, so ranking metrics match what the
  submission pipeline would produce for that pool.
- `paired_delta`: per-query difference of a metric between two methods, with a
  group bootstrap interval (variants of one situation share a group).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from src.data.handoff import Condition, ConditionSet, ShortlistEntry, VerifierScore
from src.data.query_normalizer import QueryNormalizer
from src.models.condition_verifier import AggregationConfig, aggregate
from src.pipeline.stages import Stage1Record, fuse_record

TIE_EPS = 1e-6


@dataclass(slots=True)
class PairCase:
    query_id: str
    positive_id: str
    negative_id: str
    violation: str


@dataclass(slots=True)
class PairwiseResult:
    wins: int = 0
    ties: int = 0
    losses: int = 0
    unscored: int = 0                     # a member of the pair is outside the scored pool
    queries: set[str] = field(default_factory=set)
    by_violation: dict[str, list[int]] = field(default_factory=dict)  # violation -> [w, t, l]

    @property
    def n_pairs(self) -> int:
        return self.wins + self.ties + self.losses

    def to_dict(self) -> dict[str, Any]:
        n = max(self.n_pairs, 1)
        return {
            "n_pairs": self.n_pairs,
            "n_queries": len(self.queries),
            "win_rate": round(self.wins / n, 4) if self.n_pairs else None,
            "tie_rate": round(self.ties / n, 4) if self.n_pairs else None,
            "loss_rate": round(self.losses / n, 4) if self.n_pairs else None,
            "unscored_pairs": self.unscored,
            "by_violation": {
                v: {"n": sum(c), "win_rate": round(c[0] / max(sum(c), 1), 4), "tie_rate": round(c[1] / max(sum(c), 1), 4)}
                for v, c in sorted(self.by_violation.items())
            },
        }


def pairwise_preference(
    scores: dict[str, dict[str, float]], cases: Iterable[PairCase], eps: float = TIE_EPS
) -> PairwiseResult:
    res = PairwiseResult()
    for case in cases:
        q = scores.get(case.query_id, {})
        if case.positive_id not in q or case.negative_id not in q:
            res.unscored += 1
            continue
        diff = q[case.positive_id] - q[case.negative_id]
        slot = 0 if diff > eps else (1 if diff >= -eps else 2)
        if slot == 0:
            res.wins += 1
        elif slot == 1:
            res.ties += 1
        else:
            res.losses += 1
        res.queries.add(case.query_id)
        res.by_violation.setdefault(case.violation, [0, 0, 0])[slot] += 1
    return res


def scores_by_query(rows: Iterable[VerifierScore], field_name: str = "score") -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        v = getattr(r, field_name)
        if v is not None:
            out.setdefault(r.query_id, {})[r.candidate_id] = float(v)
    return out


def stage1_scores(shortlist: dict[str, ShortlistEntry]) -> dict[str, dict[str, float]]:
    return {q: {c.id: float(c.cosine) for c in e.candidates} for q, e in shortlist.items()}


def reaggregate(
    rows: Iterable[VerifierScore],
    conditions: dict[str, ConditionSet],
    cfg: AggregationConfig,
) -> dict[str, dict[str, float]]:
    """Per-condition scores under another aggregation, from the raw cached values.

    Fallback rows keep their holistic score. Without a conditions file every
    stored condition is treated as required.
    """
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.scoring != "per_condition":
            continue
        if r.fallback or not r.condition_scores:
            s = float(r.holistic_score if r.holistic_score is not None else r.score)
        else:
            cs = conditions.get(r.query_id)
            conds = (
                cs.conditions
                if cs is not None and cs.status == "ok"
                else [Condition(c, None, c, True, False) for c in r.condition_scores]
            )
            s = aggregate(r.condition_scores, conds, r.holistic_score, cfg)
        out.setdefault(r.query_id, {})[r.candidate_id] = s
    return out


def build_normalizer(cfg: dict[str, Any]) -> QueryNormalizer:
    """Same construction as AutonomousCIRPipeline, so texts match the pipeline's."""
    norm_cfg = cfg.get("query_normalizer", {}) or {}
    return QueryNormalizer(
        strip_conversational_prefix=bool(norm_cfg.get("strip_conversational_prefix", True)),
        detect_negation_and_swap=bool(norm_cfg.get("detect_negation_and_swap", True)),
    )


def verifier_only_ranking(entry: ShortlistEntry, scores: dict[str, float]) -> list[str]:
    """Sort by verifier score, unscored candidates last; ties keep the shortlist order."""
    order = {c.id: c.rank for c in entry.candidates}
    return sorted(order, key=lambda cid: (-(scores.get(cid, -1.0)), order[cid]))


def stage1_record(entry: ShortlistEntry, normalizer: QueryNormalizer) -> Stage1Record:
    norm = normalizer.normalize(entry.modification_text)
    return Stage1Record(
        query_id=entry.query_id,
        reference_ids=list(entry.reference_ids),
        reference_paths=[],
        canonical_text=norm.canonical_text,
        removed_concepts=list(norm.removed_concepts),
        is_multi_image=len(entry.reference_ids) > 1,
        has_negation=norm.has_negation,
        is_swap_or_remove=norm.is_swap_or_remove,
        candidate_ids=[c.id for c in entry.candidates],
        candidate_paths=[],
        stage1_scores=[float(c.cosine) for c in entry.candidates],
        # No max_ref_sim -> no clone penalty for that candidate.
        max_ref_sims=[float(c.max_ref_sim) if c.max_ref_sim is not None else 0.0 for c in entry.candidates],
    )


def fused_ranking(
    record: Stage1Record, scores: dict[str, float], fusion_cfg: dict[str, Any], k: int = 50
) -> list[str]:
    return [c.image_id for c in fuse_record(record, scores, fusion_cfg, k)]


@dataclass(slots=True)
class PairedDelta:
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float | None
    ci_high: float | None
    improved: int
    worse: int
    same: int
    n_queries: int
    n_groups: int

    def to_dict(self) -> dict[str, Any]:
        r = lambda x: None if x is None else round(float(x), 5)  # noqa: E731
        return {
            "mean_a": r(self.mean_a), "mean_b": r(self.mean_b), "delta_b_minus_a": r(self.delta),
            "ci95": [r(self.ci_low), r(self.ci_high)], "improved": self.improved,
            "worse": self.worse, "same": self.same, "n_queries": self.n_queries, "n_groups": self.n_groups,
        }


def paired_delta(
    a: dict[str, float],
    b: dict[str, float],
    group_of: dict[str, str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    min_groups_for_ci: int = 10,
) -> PairedDelta:
    """Mean of b - a over common queries; 95% bootstrap CI resampling whole groups."""
    qids = sorted(set(a) & set(b))
    d = np.asarray([b[q] - a[q] for q in qids], dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for i, q in enumerate(qids):
        groups.setdefault((group_of or {}).get(q, q), []).append(i)
    lo = hi = None
    if len(groups) >= min_groups_for_ci and n_boot > 0:
        rng = np.random.default_rng(seed)
        members = list(groups.values())
        sums = np.asarray([d[m].sum() for m in members])
        sizes = np.asarray([len(m) for m in members])
        idx = rng.integers(0, len(members), size=(n_boot, len(members)))
        boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return PairedDelta(
        mean_a=float(np.mean([a[q] for q in qids])) if qids else 0.0,
        mean_b=float(np.mean([b[q] for q in qids])) if qids else 0.0,
        delta=float(d.mean()) if qids else 0.0,
        ci_low=lo,
        ci_high=hi,
        improved=int((d > TIE_EPS).sum()),
        worse=int((d < -TIE_EPS).sum()),
        same=int((np.abs(d) <= TIE_EPS).sum()),
        n_queries=len(qids),
        n_groups=len(groups),
    )
