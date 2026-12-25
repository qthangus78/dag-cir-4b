"""Contribution #2: Uncertainty-Gated Cross-Modal Pointwise Reranker.

Implements:
1. `AdaptiveRerankGate`: Inspects Stage-1 retrieval margin (s_1 - s_5), the entropy
   of the temperature-softmaxed Stage-1 scores, multi-image status, and negation cues
   to decide dynamically how many candidates M in [min_rerank_k, max_rerank_k]
   require expensive VLM cross-attention.
2. `CrossModalReranker`: Computes pointwise matching probability
       s_rerank(i) = P("yes" | Query, Candidate_i)
                   = exp(l_yes) / (exp(l_yes) + exp(l_no))
   following the PinPoint reranking formulation, using open-weight Apache-2.0
   `Qwen/Qwen3-VL-Reranker-2B` (~2.128B params) with its official prompt layout
   (system prompt + <Instruct>/<Query>/<Document>). Includes an automatic local
   fine-grained visual-attribute reranker fallback when running on CPU without weights.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(slots=True)
class GateDecision:
    rerank_k: int
    top1_top5_margin: float
    normalized_entropy: float
    triggered_full_pool: bool
    reason: str


class AdaptiveRerankGate:
    """Dynamically adjusts Stage-2 rerank pool size to slash average query latency."""

    def __init__(
        self,
        min_rerank_k: int = 15,
        max_rerank_k: int = 50,
        margin_threshold: float = 0.065,
        entropy_threshold: float = 3.45,
        temperature: float = 0.07,
    ) -> None:
        self.min_rerank_k = min_rerank_k
        self.max_rerank_k = max_rerank_k
        self.margin_threshold = margin_threshold
        self.entropy_threshold = entropy_threshold
        self.temperature = temperature

    def decide(
        self,
        stage1_scores: np.ndarray,
        is_multi_image: bool = False,
        has_negation: bool = False,
    ) -> GateDecision:
        n = len(stage1_scores)
        if n == 0:
            return GateDecision(0, 0.0, 0.0, False, "empty_pool")

        k_low = min(self.min_rerank_k, n)
        k_high = min(self.max_rerank_k, n)

        s1 = float(stage1_scores[0])
        s5 = float(stage1_scores[min(4, n - 1)])
        margin = s1 - s5

        scaled = (stage1_scores - np.max(stage1_scores)) / max(self.temperature, 1e-4)
        probs = np.exp(scaled)
        probs = probs / np.maximum(np.sum(probs), 1e-8)
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))

        if is_multi_image:
            return GateDecision(k_high, margin, entropy, True, "multi_image_query")
        if has_negation:
            return GateDecision(k_high, margin, entropy, True, "explicit_negation_cue")
        if margin < self.margin_threshold:
            return GateDecision(k_high, margin, entropy, True, "low_top1_top5_margin")
        if entropy > self.entropy_threshold:
            return GateDecision(k_high, margin, entropy, True, "high_score_entropy")

        return GateDecision(k_low, margin, entropy, False, "high_confidence_fast_path")


# Prompt layout of Qwen3-VL-Reranker (QwenLM/Qwen3-VL-Embedding,
# src/models/qwen3_vl_reranker.py). The model was trained on exactly this layout,
# so its yes/no score is only calibrated when the layout is reproduced verbatim.
QWEN3_VL_RERANKER_SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".'
)
# Fixed task-level instruction: identical for every query, never edited per query (CR-05).
DEFAULT_CIR_INSTRUCTION = (
    "Given one or more reference images and a modification text, judge whether the "
    "candidate image shows the reference content with the requested modification applied."
)
_IMAGE_FACTOR = 32  # Qwen3-VL: patch 16 x spatial merge 2


class CrossModalReranker:
    """Pointwise Yes/No probability reranker backed by Qwen3-VL-Reranker-2B."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-Reranker-2B",
        dtype: str = "bfloat16",
        batch_size: int = 8,
        device: str = "cuda",
        allow_fallback: bool = True,
        local_backbone: Any = None,
        instruction: str = DEFAULT_CIR_INSTRUCTION,
        min_pixels: int = 4 * _IMAGE_FACTOR * _IMAGE_FACTOR,
        max_pixels: int = 1800 * _IMAGE_FACTOR * _IMAGE_FACTOR,
        revision: str | None = None,
        shared_embedding: Any = None,
        prefetch_batches: bool = False,
    ) -> None:
        self.model_name = model_name
        self.license_name = "Apache-2.0"
        self.declared_params = 2_128_000_000
        self.batch_size = max(1, int(batch_size))
        self.prefetch_batches = prefetch_batches
        self.instruction = instruction
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.torch_module: Any = None
        self._base_model: Any = None
        self._score_weight: Any = None
        self._autocast_dtype: Any = None  # set by attach_adapter
        self._processor: Any = None
        self._local_backbone = local_backbone
        self._using_fallback = False

        if model_name == "lightweight_local_reranker":
            self.declared_params = 0
            self._using_fallback = True
            return

        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            self.device = (
                device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
            )
            torch_dtype = (
                torch.bfloat16
                if (dtype == "bfloat16" and self.device == "cuda")
                else (torch.float16 if self.device == "cuda" else torch.float32)
            )
            if shared_embedding is not None:
                from src.models.shared_qwen import qwen_device_and_dtype

                self.device, torch_dtype = qwen_device_and_dtype(device, dtype)
            self._processor = AutoProcessor.from_pretrained(
                model_name, trust_remote_code=True, padding_side="left", revision=revision
            )
            lm = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name, torch_dtype=torch_dtype, trust_remote_code=True, revision=revision
            ).eval()
            if shared_embedding is not None:
                from src.models.shared_qwen import bind_shared_qwen

                bind_shared_qwen(shared_embedding, lm)
            lm.to(self.device)
            if shared_embedding is not None:
                lm.lm_head.weight = lm.model.language_model.embed_tokens.weight
            # The full module is audited (CR-03); scoring only runs the decoder trunk.
            self.torch_module = lm
            self._base_model = lm.model

            vocab = self._processor.tokenizer.get_vocab()
            lm_head = lm.lm_head.weight.data
            # sigmoid(h . (w_yes - w_no)) == two-way softmax over the {no, yes} logits.
            self._score_weight = (lm_head[vocab["yes"]] - lm_head[vocab["no"]]).float()
        except Exception as exc:
            if not allow_fallback:
                raise
            print(
                f"[Reranker] '{model_name}' unavailable locally ({exc.__class__.__name__}). "
                f"Using calibrated cross-attribute local reranker for verification."
            )
            self._using_fallback = True
            self.torch_module = self._base_model = self._processor = self._score_weight = None

    @property
    def using_fallback(self) -> bool:
        """True when the local heuristic replaces the configured VLM reranker."""
        return self._using_fallback

    def attach_adapter(self, spec: dict[str, Any]) -> Any:
        """Add the frozen LoRA adapter of the config; returns its parameters for the audit."""
        import torch

        from src.models.reranker_adapter import attach_reranker_adapter

        dtype = next(self.torch_module.parameters()).dtype
        parameters = attach_reranker_adapter(self.torch_module, spec, self.model_name)
        # The adapter keeps float32 weights. It was trained and evaluated under autocast.
        self._autocast_dtype = None if dtype == torch.float32 else dtype
        return parameters

    def score_candidates(
        self,
        reference_paths: list[str],
        modification_text: str,
        candidate_paths: list[str],
        removed_concepts: list[str] | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Returns P('yes' | Query, Candidate_i) in [0, 1] for each candidate path.

        `instruction` replaces the task instruction for this call only. It must be a
        fixed template from the config (CR-05), never text written for one query.
        `reference_paths` may be empty: the query is then text only.
        """
        if not candidate_paths:
            return np.zeros(0, dtype=np.float32)

        if not self._using_fallback and self.torch_module is not None:
            return self._score_with_vlm(
                reference_paths, modification_text, candidate_paths, instruction=instruction
            )
        return self._score_with_local_verifier(
            reference_paths,
            modification_text,
            candidate_paths,
            removed_concepts=removed_concepts or [],
        )

    def _image_item(self, path: str) -> dict[str, Any]:
        return {
            "type": "image",
            "image": path,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
        }

    def build_messages(
        self,
        reference_paths: list[str],
        modification_text: str,
        candidate_path: str,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Official layout: '<Instruct>: ...' '<Query>:' [ref images] text '\\n<Document>:' [image]."""
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": "<Instruct>: " + (instruction or self.instruction)},
            {"type": "text", "text": "<Query>:"},
            *(self._image_item(p) for p in reference_paths),
            {"type": "text", "text": modification_text},
            {"type": "text", "text": "\n<Document>:"},
            self._image_item(candidate_path),
        ]
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": QWEN3_VL_RERANKER_SYSTEM_PROMPT}],
            },
            {"role": "user", "content": user_content},
        ]

    def _score_with_vlm(
        self,
        reference_paths: list[str],
        modification_text: str,
        candidate_paths: list[str],
        instruction: str | None = None,
    ) -> np.ndarray:
        import torch
        from qwen_vl_utils import fetch_image

        ref_images = [fetch_image(self._image_item(path), image_patch_size=16) for path in reference_paths]

        def prepare(start: int) -> Any:
            candidates = candidate_paths[start : start + self.batch_size]
            texts = [
                self._processor.apply_chat_template(
                    self.build_messages(reference_paths, modification_text, path, instruction),
                    tokenize=False, add_generation_prompt=True,
                )
                for path in candidates
            ]
            images = []
            for path in candidates:
                images.extend(ref_images)
                images.append(fetch_image(self._image_item(path), image_patch_size=16))
            return self._processor(
                text=texts, images=images, padding=True, do_resize=False, return_tensors="pt",
            )

        starts = range(0, len(candidate_paths), self.batch_size)
        prefetch = self.prefetch_batches and self.device == "cuda" and len(starts) > 1
        executor = ThreadPoolExecutor(max_workers=1) if prefetch else nullcontext()
        probs: list[float] = []
        with executor as worker, torch.inference_mode():
            pending = worker.submit(prepare, starts[0]) if worker else None
            for i, start in enumerate(starts):
                inputs = pending.result() if pending is not None else prepare(start)
                if worker and i + 1 < len(starts):
                    pending = worker.submit(prepare, starts[i + 1])
                # Left padding: position -1 is the last prompt token of every row.
                inputs = inputs.to(self.device)
                with torch.autocast(self.device, dtype=self._autocast_dtype) if self._autocast_dtype else nullcontext():
                    hidden = self._base_model(**inputs, use_cache=False).last_hidden_state[:, -1]
                logits = hidden.float() @ self._score_weight.to(hidden.device)
                probs.extend(torch.sigmoid(logits).cpu().tolist())

        return np.asarray(probs, dtype=np.float32)

    def _score_with_local_verifier(
        self,
        reference_paths: list[str],
        modification_text: str,
        candidate_paths: list[str],
        removed_concepts: list[str],
    ) -> np.ndarray:
        """Fine-grained slot-level cross-verification for zero-weight CPU execution."""
        from src.models.backbones import LightweightLocalVisualTextBackbone

        helper = (
            self._local_backbone
            if isinstance(self._local_backbone, LightweightLocalVisualTextBackbone)
            else LightweightLocalVisualTextBackbone()
        )
        txt_slots = helper._extract_text_slots(modification_text)
        if reference_paths:
            ref_slots = np.mean([helper._extract_image_slots(p) for p in reference_paths], axis=0)
        else:  # text-only query (e.g. a condition tied to no reference image)
            ref_slots = np.zeros_like(txt_slots)

        # Desired target profile preserves unmodified reference traits while enforcing text deltas
        active_mask = (np.abs(txt_slots) > 0.2).astype(np.float32)
        target_profile = (1.0 - 0.75 * active_mask) * ref_slots + np.maximum(txt_slots, 0.0)

        # Penalize candidates that still exhibit explicitly negated/removed visual slots
        negated_mask = (txt_slots < -0.2).astype(np.float32)
        if removed_concepts:
            joined = " ".join(removed_concepts)
            for slot_idx, kws in helper.CONCEPT_SLOTS.items():
                if any(kw in joined for kw in kws):
                    negated_mask[slot_idx] = 1.0

        scores: list[float] = []
        t_norm = max(float(np.linalg.norm(target_profile)), 1e-6)
        for c_path in candidate_paths:
            c_slots = helper._extract_image_slots(c_path)
            c_norm = max(float(np.linalg.norm(c_slots)), 1e-6)
            sim = float(np.dot(target_profile, c_slots) / (t_norm * c_norm))
            neg_violation = float(np.dot(negated_mask, np.maximum(c_slots, 0.0)))
            logit = 4.2 * sim - 1.6 * neg_violation - 0.8
            prob = 1.0 / (1.0 + math.exp(-float(np.clip(logit, -20.0, 20.0))))
            scores.append(prob)

        return np.asarray(scores, dtype=np.float32)
