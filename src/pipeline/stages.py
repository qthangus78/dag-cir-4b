"""Model-free pieces of the pipeline shared by one-pass and two-phase execution.

`AutonomousCIRPipeline.retrieve_one` and the `fuse` phase of
`scripts/run_retrieval.py` both call `gate_decision` and `fuse_record` on the
same `Stage1Record`, so a two-phase run produces exactly the ranking a one-pass
run would (REQ CR-06: the submission comes from the method in the report).

Only the gate thresholds, the fusion weights and `top_k` may change between the
stage-1 run and the fuse step; everything that shapes the stored stage-1 or
reranker outputs is fingerprinted and checked (`stage1_fingerprint`,
`rerank_fingerprint`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.schemas import RetrievalCandidate
from src.models.reranker import AdaptiveRerankGate


@dataclass(slots=True)
class Stage1Record:
    """Everything Stage 2 and the fusion need about one query (JSON-serializable)."""

    query_id: str
    reference_ids: list[str]
    reference_paths: list[str]
    canonical_text: str
    removed_concepts: list[str]
    is_multi_image: bool
    has_negation: bool
    is_swap_or_remove: bool
    candidate_ids: list[str]
    candidate_paths: list[str]
    stage1_scores: list[float]
    max_ref_sims: list[float]
    stage1_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Stage1Record:
        return cls(**json.loads(line))


def _fingerprint(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def stage1_fingerprint(cfg: dict[str, Any]) -> str:
    """Config that determines the stored stage-1 candidates and scores."""
    gate_cfg = cfg.get("reranker", {}).get("adaptive_gate", {})
    # Throughput-only knobs do not change the outputs.
    retriever = {
        k: v for k, v in cfg.get("retriever", {}).items() if k not in ("image_loader_workers",)
    }
    payload: dict[str, Any] = {
        "retriever": retriever,
        "query_normalizer": cfg.get("query_normalizer", {}),
        "index": cfg.get("index", {}),
        "stage1_pool_size": gate_cfg.get("stage1_pool_size", 50),
    }
    # The checkpoint's CONTENT, not just its path: retraining the head into the same
    # file is a different method (REQ CR-06). Only added when a head is in use, so
    # fingerprints of head-less configs are unchanged.
    head = retriever.get("dag_head", {}) or {}
    ckpt = head.get("checkpoint_path")
    if head.get("enabled") and ckpt and Path(ckpt).is_file():
        payload["dag_head_checkpoint_sha256"] = _file_sha256(Path(ckpt))
    return _fingerprint(payload)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rerank_fingerprint(cfg: dict[str, Any]) -> str:
    """Config that determines the stored reranker probabilities."""
    r = cfg.get("reranker", {})
    keys = ("model_name", "dtype", "instruction", "min_pixels", "max_pixels")
    payload = {k: r.get(k) for k in keys}
    if r.get("revision"):
        payload["revision"] = r["revision"]
    if r.get("adapter"):
        payload["adapter"] = [r["adapter"]["sha256"], r["adapter"]["config_sha256"]]
    return _fingerprint(payload)


def build_gate(cfg: dict[str, Any]) -> tuple[AdaptiveRerankGate, bool]:
    gate_cfg = cfg.get("reranker", {}).get("adaptive_gate", {})
    gate = AdaptiveRerankGate(
        min_rerank_k=int(gate_cfg.get("min_rerank_k", 15)),
        max_rerank_k=int(gate_cfg.get("max_rerank_k", 50)),
        margin_threshold=float(gate_cfg.get("margin_threshold", 0.065)),
        entropy_threshold=float(gate_cfg.get("entropy_threshold", 3.45)),
    )
    return gate, bool(gate_cfg.get("enabled", True))


def gate_decision(
    record: Stage1Record, gate: AdaptiveRerankGate, gate_enabled: bool
) -> tuple[int, str]:
    """How many of the record's candidates Stage 2 must score, and why."""
    n = len(record.candidate_ids)
    if not gate_enabled:
        return n, "gate_disabled"
    decision = gate.decide(
        np.asarray(record.stage1_scores, dtype=np.float32),
        is_multi_image=record.is_multi_image,
        has_negation=record.has_negation,
    )
    return decision.rerank_k, decision.reason


def fuse_record(
    record: Stage1Record,
    rerank_probs: dict[str, float],
    fusion_cfg: dict[str, Any],
    k_final: int,
) -> list[RetrievalCandidate]:
    """Stage 3: calibrated score fusion + reference-clone suppression -> top-k."""
    if not record.candidate_ids:
        return []
    alpha = float(fusion_cfg.get("rerank_weight_alpha", 0.68))
    clone_thresh = float(fusion_cfg.get("clone_similarity_threshold", 0.965))
    clone_gamma = float(fusion_cfg.get("clone_penalty_gamma", 0.25))
    neg_extra = float(fusion_cfg.get("negation_boost_penalty", 0.15))
    tail_prior = float(fusion_cfg.get("tail_prior_scale", 0.35))

    stage1_scores = np.asarray(record.stage1_scores, dtype=np.float32)
    # Stage-1 min-max normalized scores in [0, 1]
    s1_min, s1_max = float(np.min(stage1_scores)), float(np.max(stage1_scores))
    s1_span = max(s1_max - s1_min, 1e-6)
    s1_norm = (stage1_scores - s1_min) / s1_span

    candidates: list[RetrievalCandidate] = []
    for idx, cid in enumerate(record.candidate_ids):
        s1_raw = float(stage1_scores[idx])
        s1_cal = float(s1_norm[idx])
        r_prob = rerank_probs.get(cid)

        # Penalize unchanged visual clones of a reference image
        penalty = 0.0
        if float(record.max_ref_sims[idx]) > clone_thresh:
            penalty = clone_gamma + (neg_extra if record.is_swap_or_remove else 0.0)

        if r_prob is not None:
            fused = (1.0 - alpha) * s1_cal + alpha * r_prob - penalty
        else:
            # Non-reranked tail: stand-in P(yes) = tail_prior * s1_cal
            fused = (1.0 - alpha) * s1_cal + alpha * (tail_prior * s1_cal) - penalty

        candidates.append(
            RetrievalCandidate(
                image_id=cid,
                final_score=round(fused, 6),
                stage1_score=round(s1_raw, 6),
                rerank_score=round(r_prob, 6) if r_prob is not None else None,
                clone_penalty=round(penalty, 6),
            )
        )

    candidates.sort(key=lambda c: (c.final_score, c.stage1_score), reverse=True)
    return candidates[: max(1, min(50, int(k_final)))]
