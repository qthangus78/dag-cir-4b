"""Autonomous Two-Stage Composed Image Retrieval Pipeline (DAG-CIR-4B).

Strictly adheres to all CS419 rules:
- 100% Autonomous inference (zero manual prompt/result intervention)
- Strictly <= 4,000,000,000 combined neural parameters (audited at startup)
- Open-weight, permissively licensed models only (zero proprietary APIs)
- Supports 1..N reference images + modification text -> Top-K (1 <= K <= 50) IDs
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Any
import yaml

import numpy as np

from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import CIRQuery, CorpusItem, QueryPrediction
from src.evaluation.profiler import SystemProfiler
from src.indexing.faiss_index import OfflineVectorIndex
from src.models.backbones import BaseMultimodalBackbone, build_backbone, l2_normalize
from src.models.dag_cir_head import DAGCIRCombiner
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.reranker import CrossModalReranker
from src.pipeline.stages import Stage1Record, build_gate, fuse_record, gate_decision


class FallbackModelError(RuntimeError):
    """Raised when strict mode is requested but a configured model is not actually running."""


def build_reranker(
    cfg: dict[str, Any], allow_fallback: bool, local_backbone: Any = None
) -> CrossModalReranker:
    """Loads the configured Stage-2 reranker (strict mode raises FallbackModelError)."""
    rerank_cfg = cfg.get("reranker", {})
    try:
        return CrossModalReranker(
            model_name=str(rerank_cfg.get("model_name", "Qwen/Qwen3-VL-Reranker-2B")),
            dtype=str(rerank_cfg.get("dtype", "bfloat16")),
            batch_size=int(rerank_cfg.get("batch_size", 8)),
            device=str(cfg.get("retriever", {}).get("device", "cuda")),
            allow_fallback=allow_fallback,
            local_backbone=local_backbone,
            **{k: rerank_cfg[k] for k in ("instruction", "min_pixels", "max_pixels") if k in rerank_cfg},
        )
    except Exception as exc:
        raise FallbackModelError(
            f"Strict mode: cannot load reranker '{rerank_cfg.get('model_name')}' "
            f"({exc.__class__.__name__}: {exc}). Install the weights, or pass "
            f"--allow-fallback for a debug-only run."
        ) from exc


def register_reranker(
    auditor: PipelineComplianceAuditor, reranker: CrossModalReranker, cfg: dict[str, Any]
) -> None:
    rerank_cfg = cfg.get("reranker", {})
    auditor.register_component(
        role="Stage-2 Cross-Modal Reranker",
        model_name=(
            f"lightweight_local_reranker (FALLBACK for {reranker.model_name})"
            if reranker.using_fallback
            else str(rerank_cfg.get("model_name", reranker.model_name))
        ),
        license_name=str(rerank_cfg.get("model_license", reranker.license_name)),
        declared_params=int(rerank_cfg.get("expected_params", reranker.declared_params)),
        torch_module=reranker.torch_module,
        dtype=str(rerank_cfg.get("dtype", "bfloat16")),
    )


def reranker_fallbacks(reranker: CrossModalReranker | None) -> list[str]:
    if reranker is not None and reranker.using_fallback:
        return [
            f"reranker: configured '{reranker.model_name}', running 'lightweight_local_reranker'"
        ]
    return []


def score_record(
    reranker: CrossModalReranker, record: Stage1Record, candidate_ids: list[str]
) -> dict[str, float]:
    """P(yes) for candidate_ids (a subset of the record's pool), keyed by image id."""
    if not candidate_ids:
        return {}
    path_of = dict(zip(record.candidate_ids, record.candidate_paths))
    probs = reranker.score_candidates(
        reference_paths=record.reference_paths,
        modification_text=record.canonical_text,
        candidate_paths=[path_of[c] for c in candidate_ids],
        removed_concepts=record.removed_concepts,
    )
    return {cid: float(p) for cid, p in zip(candidate_ids, probs)}


class AutonomousCIRPipeline:
    """Two-Stage DAG-CIR Retriever + Uncertainty-Gated Cross-Modal Reranker.

    `allow_local_fallback=True` (default, for tests/demo/CPU laptops) lets missing
    weights degrade to local stand-ins. Every substitution is listed in
    `self.fallback_components` and in the diagnostics under `model_mode`.
    `allow_local_fallback=False` (used by the submission scripts) raises
    `FallbackModelError` instead, so a submission always comes from the
    models described in the report (REQ CR-06).
    """

    def __init__(
        self,
        config: dict[str, Any] | str | Path,
        allow_local_fallback: bool = True,
        load_reranker: bool = True,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        else:
            self.cfg = dict(config)

        proj_cfg = self.cfg.get("project", {})
        if not proj_cfg.get("autonomous_mode", True):
            raise ValueError("CS419 requires autonomous_mode=True during inference.")

        # 1. Initialize Parameter & License Compliance Auditor (<= 4B Cap)
        max_budget = int(proj_cfg.get("max_parameter_budget", 4_000_000_000))
        self.auditor = PipelineComplianceAuditor(max_budget=max_budget)

        # 2. Stage 0: Deterministic Query Canonicalizer (0 neural params)
        norm_cfg = self.cfg.get("query_normalizer", {})
        self.normalizer = QueryNormalizer(
            strip_conversational_prefix=bool(
                norm_cfg.get("strip_conversational_prefix", True)
            ),
            detect_negation_and_swap=bool(
                norm_cfg.get("detect_negation_and_swap", True)
            ),
        )

        # 3. Stage 1: Multimodal Backbone + DAG-CIR Multi-Image Combiner
        ret_cfg = self.cfg.get("retriever", {})
        rrf_cfg = ret_cfg.get("multi_reference_rrf", {})
        self.multi_reference_rrf = bool(rrf_cfg.get("enabled", False))
        self.rrf_rank_constant = float(rrf_cfg["rank_constant"]) if self.multi_reference_rrf else 0.0
        if self.multi_reference_rrf and (
            not np.isfinite(self.rrf_rank_constant) or self.rrf_rank_constant <= 0
        ):
            raise ValueError("retriever.multi_reference_rrf.rank_constant must be positive and finite.")
        try:
            self.backbone: BaseMultimodalBackbone = build_backbone(
                ret_cfg, allow_fallback=allow_local_fallback
            )
        except Exception as exc:
            raise FallbackModelError(
                f"Strict mode: cannot load backbone '{ret_cfg.get('backbone_name')}' "
                f"({exc.__class__.__name__}: {exc}). Install torch/transformers and the "
                f"weights, or pass --allow-fallback for a debug-only run."
            ) from exc
        declared_backbone_params = int(
            ret_cfg.get("expected_backbone_params", self.backbone.declared_params)
        )
        self.auditor.register_component(
            role="Stage-1 Multimodal Backbone",
            model_name=(
                f"lightweight_local (FALLBACK for {ret_cfg.get('backbone_name')})"
                if self.backbone.is_fallback
                else str(ret_cfg.get("backbone_name", self.backbone.model_name))
            ),
            license_name=str(ret_cfg.get("backbone_license", self.backbone.license_name)),
            declared_params=declared_backbone_params,
            torch_module=self.backbone.torch_module,
            dtype=str(ret_cfg.get("dtype", "bfloat16")),
        )

        dag_cfg = ret_cfg.get("dag_head", {})
        self.dag_combiner = DAGCIRCombiner(
            embed_dim=self.backbone.embed_dim,
            hidden_dim=int(dag_cfg.get("hidden_dim", 1024)),
            ortho_repulsion_beta=float(dag_cfg.get("ortho_repulsion_beta", 0.22)),
            checkpoint_path=dag_cfg.get("checkpoint_path"),
            device=str(ret_cfg.get("device", "cuda")),
            enabled=bool(dag_cfg.get("enabled", True)),
            native_blend_weight=float(dag_cfg.get("native_blend_weight", 0.55)),
            expected_backbone=self.backbone_signature,
        )
        if self.dag_combiner.enabled:
            self.auditor.register_component(
                role="Stage-1 DAG-CIR Multi-Image Head",
                model_name=self.dag_combiner.model_name,
                license_name=self.dag_combiner.license_name,
                declared_params=self.dag_combiner.declared_params,
                torch_module=self.dag_combiner.torch_module,
                dtype="float32",
            )

        # 4. Stage 2: Adaptive Gate + Cross-Modal VLM Reranker
        rerank_cfg = self.cfg.get("reranker", {})
        self.reranker_enabled = bool(rerank_cfg.get("enabled", True))
        gate_cfg = rerank_cfg.get("adaptive_gate", {})
        self.stage1_pool_size = int(gate_cfg.get("stage1_pool_size", 50))
        self.gate, self.adaptive_gate_enabled = build_gate(self.cfg)

        # load_reranker=False builds a Stage-1-only pipeline (two-phase execution:
        # the reranker is loaded later in its own process, see scripts/run_retrieval.py).
        self.reranker: CrossModalReranker | None = None
        if self.reranker_enabled and load_reranker:
            self.reranker = build_reranker(
                self.cfg, allow_fallback=allow_local_fallback, local_backbone=self.backbone
            )
            register_reranker(self.auditor, self.reranker, self.cfg)

        # Verify strict <= 4B compliance before serving any request
        self.auditor.verify_all()

        # Detect every configured model that is NOT actually running (REQ CR-06)
        self.allow_local_fallback = allow_local_fallback
        self.fallback_components = self._detect_fallbacks(ret_cfg, dag_cfg)
        if self.fallback_components:
            details = "".join(f"\n  - {c}" for c in self.fallback_components)
            if not allow_local_fallback:
                raise FallbackModelError(
                    "Strict mode: the configured models are not all running, so the "
                    f"output would not come from the method in the report:{details}"
                )
            print(
                f"[Pipeline] WARNING: FALLBACK MODE, results are NOT valid for submission:{details}"
            )

        # 5. Offline Index & Profiler
        idx_cfg = self.cfg.get("index", {})
        self.index = OfflineVectorIndex(
            embed_dim=self.backbone.embed_dim,
            index_type=str(idx_cfg.get("index_type", "FlatIP")),
            prefer_faiss=(str(idx_cfg.get("backend", "faiss")).lower() == "faiss"),
        )
        self.profiler = SystemProfiler()

    def _detect_fallbacks(
        self, ret_cfg: dict[str, Any], dag_cfg: dict[str, Any]
    ) -> list[str]:
        found: list[str] = []
        if self.backbone.is_fallback:
            found.append(
                f"retriever.backbone: configured '{ret_cfg.get('backbone_name')}', "
                f"running 'lightweight_local'"
            )
        ckpt = dag_cfg.get("checkpoint_path")
        if dag_cfg.get("enabled", True) and ckpt and not self.dag_combiner.has_trained_weights:
            found.append(
                f"retriever.dag_head: checkpoint '{ckpt}' not loaded, running the "
                f"training-free analytic composition (set checkpoint_path: null to "
                f"choose that mode explicitly)"
            )
        found.extend(reranker_fallbacks(self.reranker))
        return found

    @property
    def backbone_signature(self) -> str:
        """Identifies the embedding space; an index must be queried with the same one."""
        if self.backbone.is_fallback:
            return "lightweight_local"
        return str(self.cfg.get("retriever", {}).get("backbone_name", self.backbone.model_name))

    def build_gallery_index(
        self, corpus: list[CorpusItem], save_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """Offline gallery feature extraction + FAISS index creation."""
        idx_cfg = self.cfg.get("index", {})
        batch_size = int(idx_cfg.get("batch_size", 128))
        image_ids = [item.image_id for item in corpus]
        image_paths = [item.image_path for item in corpus]

        t0 = time.perf_counter()
        embeddings = self.backbone.encode_images(image_paths, batch_size=batch_size)
        encode_sec = time.perf_counter() - t0

        stats = self.index.build(
            image_ids=image_ids,
            image_paths=image_paths,
            embeddings=embeddings,
            encoding_elapsed_sec=encode_sec,
        )
        stats["backbone_model"] = self.backbone_signature
        stats["backbone_is_fallback"] = bool(self.backbone.is_fallback)
        if save_dir is not None:
            self.index.save(save_dir)
        return stats

    def load_gallery_index(self, index_dir: str | Path) -> dict[str, Any]:
        idx_cfg = self.cfg.get("index", {})
        self.index = OfflineVectorIndex.load(
            index_dir,
            prefer_faiss=(str(idx_cfg.get("backend", "faiss")).lower() == "faiss"),
        )
        built_with = self.index.indexing_stats.get("backbone_model")
        if built_with is None:
            print(
                f"[Pipeline] WARNING: index '{index_dir}' does not record its backbone; "
                f"rebuild it to verify it matches '{self.backbone_signature}'."
            )
        elif built_with != self.backbone_signature:
            raise FallbackModelError(
                f"Index '{index_dir}' was built with backbone '{built_with}' but the "
                f"pipeline is running '{self.backbone_signature}'. Rebuild the index."
            )
        return self.index.indexing_stats

    def _encode_reference_images(self, query: CIRQuery) -> np.ndarray:
        """Reuses precomputed gallery vectors when reference ID is in index, else encodes."""
        vecs: list[np.ndarray] = []
        missing_indices: list[int] = []
        missing_paths: list[str] = []

        for idx, path in enumerate(query.reference_paths):
            cached = None
            if idx < len(query.reference_ids):
                cached = self.index.get_embedding_by_id(query.reference_ids[idx])
            if cached is not None:
                vecs.append(cached)
            else:
                vecs.append(np.zeros(self.backbone.embed_dim, dtype=np.float32))
                missing_indices.append(idx)
                missing_paths.append(path)

        if missing_paths:
            encoded = self.backbone.encode_images(missing_paths, batch_size=len(missing_paths))
            for pos, enc_vec in zip(missing_indices, encoded):
                vecs[pos] = enc_vec

        return np.stack(vecs, axis=0)

    def _k_final(self, top_k: int | None) -> int:
        sub_cfg = self.cfg.get("submission", {})
        return max(1, min(50, int(top_k or sub_cfg.get("top_k", 50))))

    def run_stage1(self, query: CIRQuery, top_k: int | None = None) -> Stage1Record:
        """Stage 0 (normalizer) + Stage 1 (backbone + DAG head + index search)."""
        t0 = time.perf_counter()
        k_final = self._k_final(top_k)

        norm_q = self.normalizer.normalize(query.modification_text)
        text_vec = self.backbone.encode_texts([norm_q.canonical_text], batch_size=1)[0]
        ref_vecs = self._encode_reference_images(query)

        # Backbone-native composed query for EVERY reference (multi-image included);
        # the DAG head pools them with its text-conditioned attention.
        n_refs = len(query.reference_paths)
        native_vecs = self.backbone.encode_native_composed(
            list(query.reference_paths), [norm_q.canonical_text] * n_refs, batch_size=n_refs
        )

        q_composed, _ = self.dag_combiner.compose_single(
            ref_vecs=ref_vecs,
            text_vec=text_vec,
            is_swap_or_remove=norm_q.is_swap_or_remove,
            has_negation=norm_q.has_negation,
            native_composed_vecs=native_vecs,
        )

        pool_k = max(k_final, self.stage1_pool_size)
        cand_ids, stage1_scores = self.index.search(
            q_composed,
            top_k=pool_k,
            exclude_ids=set(query.reference_ids),
        )
        if self.multi_reference_rrf and n_refs > 1:
            per_reference = native_vecs if native_vecs is not None else l2_normalize(ref_vecs + text_vec)
            cand_ids, stage1_scores = self._multi_reference_pool(
                cand_ids, q_composed, per_reference, pool_k, set(query.reference_ids)
            )
        max_ref_sims: list[float] = []
        if cand_ids:
            # Max cosine of each candidate to any reference image (one matrix product).
            cand_vecs = self.index.get_embeddings_by_ids(cand_ids)
            max_ref_sims = [float(v) for v in np.max(cand_vecs @ ref_vecs.T, axis=1)]

        return Stage1Record(
            query_id=query.query_id,
            reference_ids=list(query.reference_ids),
            reference_paths=list(query.reference_paths),
            canonical_text=norm_q.canonical_text,
            removed_concepts=list(norm_q.removed_concepts),
            is_multi_image=query.is_multi_image,
            has_negation=norm_q.has_negation,
            is_swap_or_remove=norm_q.is_swap_or_remove,
            candidate_ids=list(cand_ids),
            candidate_paths=[self.index.image_paths[c] for c in cand_ids],
            stage1_scores=[float(v) for v in stage1_scores],
            max_ref_sims=max_ref_sims,
            stage1_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def _multi_reference_pool(
        self,
        pooled_ids: list[str],
        composed: np.ndarray,
        per_reference: np.ndarray,
        top_k: int,
        exclude_ids: set[str],
    ) -> tuple[list[str], np.ndarray]:
        """Select pool membership by RRF, then order with the original cosine score."""
        ranked_lists = [pooled_ids]
        for vector in per_reference:
            image_ids, _ = self.index.search(vector, top_k=top_k, exclude_ids=exclude_ids)
            ranked_lists.append(image_ids)

        rank_scores: dict[str, float] = {}
        for image_ids in ranked_lists:
            for rank, image_id in enumerate(image_ids, start=1):
                rank_scores[image_id] = rank_scores.get(image_id, 0.0) + 1.0 / (self.rrf_rank_constant + rank)
        selected = sorted(rank_scores, key=lambda image_id: (-rank_scores[image_id], image_id))[:top_k]
        if not selected:
            return [], np.empty(0, dtype=np.float32)

        scores = self.index.get_embeddings_by_ids(selected) @ l2_normalize(composed[None, :])[0]
        order = np.argsort(-scores, kind="stable")
        return [selected[i] for i in order], scores[order]

    def rerank_record(self, record: Stage1Record) -> tuple[dict[str, float], int, str | None]:
        """Stage 2 on the gate-selected head of the candidate pool."""
        if not (self.reranker_enabled and record.candidate_ids):
            return {}, 0, None
        if self.reranker is None:
            raise RuntimeError(
                "Reranker not loaded (load_reranker=False): use the two-phase CLI "
                "(--phase rerank) or build the pipeline with load_reranker=True."
            )
        k, reason = gate_decision(record, self.gate, self.adaptive_gate_enabled)
        probs = score_record(self.reranker, record, record.candidate_ids[:k])
        return probs, k, reason

    def retrieve_one(self, query: CIRQuery, top_k: int | None = None) -> QueryPrediction:
        """Executes full Stage 0 -> Stage 1 -> Gate -> Stage 2 -> Fusion for one query."""
        t0 = time.perf_counter()
        k_final = self._k_final(top_k)
        record = self.run_stage1(query, top_k=k_final)
        if not record.candidate_ids:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return QueryPrediction(query_id=query.query_id, ranked_image_ids=[], latency_ms=elapsed)

        rerank_probs, reranked_count, gate_reason = self.rerank_record(record)
        top_candidates = fuse_record(record, rerank_probs, self.cfg.get("fusion", {}), k_final)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return QueryPrediction(
            query_id=query.query_id,
            ranked_image_ids=[c.image_id for c in top_candidates],
            candidates=top_candidates,
            reranked_count=reranked_count,
            latency_ms=round(elapsed_ms, 3),
            gate_reason=gate_reason,
        )

    def retrieve_batch(
        self, queries: list[CIRQuery], top_k: int | None = None
    ) -> tuple[list[QueryPrediction], dict[str, Any]]:
        """Runs autonomous batch retrieval and collects full latency/VRAM diagnostics."""
        self.profiler.start_session()
        predictions: list[QueryPrediction] = []
        for q in queries:
            pred = self.retrieve_one(q, top_k=top_k)
            self.profiler.record_query(pred.latency_ms, pred.reranked_count)
            predictions.append(pred)

        perf_summary = self.profiler.end_session()
        diagnostics = {
            "model_mode": {
                "fallback_mode": bool(self.fallback_components),
                "fallback_components": list(self.fallback_components),
                "valid_for_submission": not self.fallback_components,
                "dag_head_enabled": bool(self.dag_combiner.enabled),
                "dag_head_trained": bool(self.dag_combiner.has_trained_weights),
            },
            "compliance_audit": self.auditor.to_dict(),
            "offline_indexing_cost": self.index.indexing_stats,
            "runtime_performance": perf_summary,
            # How often each gate rule fired: the basis for any latency-saving claim.
            "rerank_gate_reasons": dict(
                Counter(p.gate_reason for p in predictions if p.gate_reason)
            ),
        }
        return predictions, diagnostics
