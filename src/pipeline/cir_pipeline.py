"""Autonomous Two-Stage Composed Image Retrieval Pipeline (DAG-CIR-4B).

Strictly adheres to all CS419 rules:
- 100% Autonomous inference (zero manual prompt/result intervention)
- Strictly <= 4,000,000,000 combined neural parameters (audited at startup)
- Open-weight, permissively licensed models only (zero proprietary APIs)
- Supports 1..N reference images + modification text -> Top-K (1 <= K <= 50) IDs
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import yaml

import numpy as np

from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import (
    CIRQuery,
    CorpusItem,
    QueryPrediction,
    RetrievalCandidate,
)
from src.evaluation.profiler import SystemProfiler
from src.indexing.faiss_index import OfflineVectorIndex
from src.models.backbones import BaseMultimodalBackbone, build_backbone
from src.models.dag_cir_head import DAGCIRCombiner
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.reranker import AdaptiveRerankGate, CrossModalReranker


class FallbackModelError(RuntimeError):
    """Raised when strict mode is requested but a configured model is not actually running."""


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
        )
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
        self.gate = AdaptiveRerankGate(
            min_rerank_k=int(gate_cfg.get("min_rerank_k", 15)),
            max_rerank_k=int(gate_cfg.get("max_rerank_k", 50)),
            margin_threshold=float(gate_cfg.get("margin_threshold", 0.065)),
            entropy_threshold=float(gate_cfg.get("entropy_threshold", 3.45)),
        )
        self.adaptive_gate_enabled = bool(gate_cfg.get("enabled", True))

        self.reranker: CrossModalReranker | None = None
        if self.reranker_enabled:
            try:
                self.reranker = CrossModalReranker(
                    model_name=str(rerank_cfg.get("model_name", "Qwen/Qwen3-VL-Reranker-2B")),
                    dtype=str(rerank_cfg.get("dtype", "bfloat16")),
                    batch_size=int(rerank_cfg.get("batch_size", 8)),
                    device=str(ret_cfg.get("device", "cuda")),
                    allow_fallback=allow_local_fallback,
                    local_backbone=self.backbone,
                )
            except Exception as exc:
                raise FallbackModelError(
                    f"Strict mode: cannot load reranker '{rerank_cfg.get('model_name')}' "
                    f"({exc.__class__.__name__}: {exc}). Install the weights, or pass "
                    f"--allow-fallback for a debug-only run."
                ) from exc
            self.auditor.register_component(
                role="Stage-2 Cross-Modal Reranker",
                model_name=(
                    f"lightweight_local_reranker (FALLBACK for {self.reranker.model_name})"
                    if self.reranker.using_fallback
                    else str(rerank_cfg.get("model_name", self.reranker.model_name))
                ),
                license_name=str(
                    rerank_cfg.get("model_license", self.reranker.license_name)
                ),
                declared_params=int(
                    rerank_cfg.get("expected_params", self.reranker.declared_params)
                ),
                torch_module=self.reranker.torch_module,
                dtype=str(rerank_cfg.get("dtype", "bfloat16")),
            )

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
        if self.reranker is not None and self.reranker.using_fallback:
            found.append(
                f"reranker: configured '{self.reranker.model_name}', running "
                f"'lightweight_local_reranker'"
            )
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

    def retrieve_one(self, query: CIRQuery, top_k: int | None = None) -> QueryPrediction:
        """Executes full Stage 0 -> Stage 1 -> Gate -> Stage 2 -> Fusion for one query."""
        t0 = time.perf_counter()
        sub_cfg = self.cfg.get("submission", {})
        k_final = int(top_k or sub_cfg.get("top_k", 50))
        k_final = max(1, min(50, k_final))

        norm_q = self.normalizer.normalize(query.modification_text)
        text_vec = self.backbone.encode_texts([norm_q.canonical_text], batch_size=1)[0]
        ref_vecs = self._encode_reference_images(query)

        native_vec = None
        if len(query.reference_paths) == 1:
            native_out = self.backbone.encode_native_composed(
                [query.reference_paths[0]], [norm_q.canonical_text], batch_size=1
            )
            if native_out is not None:
                native_vec = native_out[0]

        q_composed, _ = self.dag_combiner.compose_single(
            ref_vecs=ref_vecs,
            text_vec=text_vec,
            is_swap_or_remove=norm_q.is_swap_or_remove,
            has_negation=norm_q.has_negation,
            native_composed_vec=native_vec,
        )

        pool_k = max(k_final, self.stage1_pool_size)
        cand_ids, stage1_scores = self.index.search(
            q_composed,
            top_k=pool_k,
            exclude_ids=set(query.reference_ids),
        )
        if not cand_ids:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return QueryPrediction(query_id=query.query_id, ranked_image_ids=[], latency_ms=elapsed)

        # Stage-1 min-max normalized scores in [0, 1]
        s1_min, s1_max = float(np.min(stage1_scores)), float(np.max(stage1_scores))
        s1_span = max(s1_max - s1_min, 1e-6)
        s1_norm = (stage1_scores - s1_min) / s1_span

        # Decide how many candidates to rerank in Stage 2
        reranked_count = 0
        rerank_probs: dict[str, float] = {}
        if self.reranker_enabled and self.reranker is not None:
            if self.adaptive_gate_enabled:
                decision = self.gate.decide(
                    stage1_scores,
                    is_multi_image=query.is_multi_image,
                    has_negation=norm_q.has_negation,
                )
                reranked_count = decision.rerank_k
            else:
                reranked_count = len(cand_ids)

            sub_ids = cand_ids[:reranked_count]
            sub_paths = [self.index.image_paths[cid] for cid in sub_ids]
            probs = self.reranker.score_candidates(
                reference_paths=query.reference_paths,
                modification_text=norm_q.canonical_text,
                candidate_paths=sub_paths,
                removed_concepts=norm_q.removed_concepts,
            )
            for cid, p_val in zip(sub_ids, probs):
                rerank_probs[cid] = float(p_val)

        # Stage 3: Calibrated Score Fusion & Reference-Clone Suppression
        fus_cfg = self.cfg.get("fusion", {})
        alpha = float(fus_cfg.get("rerank_weight_alpha", 0.68))
        clone_thresh = float(fus_cfg.get("clone_similarity_threshold", 0.965))
        clone_gamma = float(fus_cfg.get("clone_penalty_gamma", 0.25))
        neg_extra = float(fus_cfg.get("negation_boost_penalty", 0.15))

        candidates: list[RetrievalCandidate] = []
        for idx, cid in enumerate(cand_ids):
            s1_raw = float(stage1_scores[idx])
            s1_cal = float(s1_norm[idx])
            r_prob = rerank_probs.get(cid)

            # Check if candidate is an unchanged visual clone of any reference image
            c_vec = self.index.get_embedding_by_id(cid)
            penalty = 0.0
            if c_vec is not None:
                max_ref_sim = float(np.max(ref_vecs @ c_vec))
                if max_ref_sim > clone_thresh:
                    penalty = clone_gamma + (neg_extra if norm_q.is_swap_or_remove else 0.0)

            if r_prob is not None:
                fused = (1.0 - alpha) * s1_cal + alpha * r_prob - penalty
            else:
                # Non-reranked tail stays smoothly ordered below calibrated reranked pool
                fused = (1.0 - alpha) * s1_cal + alpha * (0.35 * s1_cal) - penalty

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
        top_candidates = candidates[:k_final]
        ranked_ids = [c.image_id for c in top_candidates]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return QueryPrediction(
            query_id=query.query_id,
            ranked_image_ids=ranked_ids,
            candidates=top_candidates,
            reranked_count=reranked_count,
            latency_ms=round(elapsed_ms, 3),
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
            },
            "compliance_audit": self.auditor.to_dict(),
            "offline_indexing_cost": self.index.indexing_stats,
            "runtime_performance": perf_summary,
        }
        return predictions, diagnostics
