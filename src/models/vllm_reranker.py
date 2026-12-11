"""Experimental local vLLM pooling backend for the original Qwen3-VL reranker."""
from __future__ import annotations

from functools import lru_cache
import importlib.metadata
from typing import Any

import numpy as np

from src.models.reranker import CrossModalReranker, DEFAULT_CIR_INSTRUCTION


def worker_parameter_count(model: Any) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def worker_memory(model: Any) -> dict[str, float]:
    import torch
    free, total = torch.cuda.mem_get_info()
    return {'allocated_gib': torch.cuda.memory_allocated() / 2**30,
            'reserved_gib': torch.cuda.memory_reserved() / 2**30,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'free_gib': free / 2**30, 'device_total_gib': total / 2**30}


class VLLMReranker:
    """No server/client, remote model or cloud fallback is created by this wrapper."""

    using_fallback = False
    _image_item = CrossModalReranker._image_item

    def __init__(self, model_path: str, spec: dict[str, Any], settings: dict[str, Any]) -> None:
        from vllm import LLM
        from transformers import AutoProcessor
        from qwen_vl_utils import fetch_image

        if importlib.metadata.version('vllm') != settings['version']:
            raise RuntimeError('vLLM version differs from the pinned backend protocol')
        self.min_pixels = spec['min_pixels']
        self.max_pixels = spec['max_pixels']
        self.model_name = spec['id']
        self.license_name = spec['license']
        self.instruction = DEFAULT_CIR_INSTRUCTION
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)

        @lru_cache(maxsize=settings['image_cache_size'])
        def image(path: str) -> Any:
            from pathlib import Path
            if not Path(path).is_file():
                raise ValueError('vLLM inference only accepts existing local image files')
            return fetch_image(CrossModalReranker._image_item(self, path), image_patch_size=16)
        self.image = image
        print('[vllm] START engine load/compile; local weights, pooling, tensor_parallel=1', flush=True)
        self.engine = LLM(model=model_path, tokenizer=model_path, runner='pooling',
            dtype='bfloat16', tensor_parallel_size=1,
            gpu_memory_utilization=settings['gpu_memory_utilization'],
            max_model_len=settings['max_model_len'], max_num_seqs=settings['max_num_seqs'],
            max_num_batched_tokens=settings['max_num_batched_tokens'],
            limit_mm_per_prompt={'image': settings['max_images_per_prompt']},
            mm_processor_kwargs={'do_resize': False},
            hf_overrides={'architectures': ['Qwen3VLForSequenceClassification'],
                          'classifier_from_token': ['no', 'yes'], 'is_original_qwen3_reranker': True})
        counts = self.engine.apply_model(worker_parameter_count)
        if len(counts) != 1 or counts[0] <= 0:
            raise RuntimeError('Cannot audit the single-GPU vLLM worker parameters')
        self.parameter_count = int(counts[0])
        self.max_images = settings['max_images_per_prompt']
        print(f'[vllm] Engine loaded; exact worker parameters={self.parameter_count}', flush=True)

    def score_pairs(self, pairs: list[tuple[list[str], str, str]]) -> np.ndarray:
        from vllm import PoolingParams
        requests = []
        for refs, text, candidate in pairs:
            if len(refs) + 1 > self.max_images:
                raise ValueError('Too many reference images for the frozen vLLM configuration')
            messages = CrossModalReranker.build_messages(self, refs, text, candidate)
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            requests.append({'prompt': prompt, 'multi_modal_data': {
                'image': [self.image(p) for p in [*refs, candidate]]}})
        outputs = self.engine.classify(requests, pooling_params=PoolingParams(use_activation=True), use_tqdm=True)
        if len(outputs) != len(pairs):
            raise ValueError('vLLM changed the number of pair outputs')
        values = []
        for output in outputs:
            probabilities = output.outputs.probs
            if len(probabilities) != 1:
                raise ValueError('Expected original-reranker single sigmoid probability; refusing to guess a label')
            values.append(float(probabilities[0]))
        result = np.asarray(values, dtype=np.float32)
        if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
            raise ValueError('vLLM returned invalid probabilities')
        return result

    def score_candidates(self, reference_paths: list[str], modification_text: str,
                         candidate_paths: list[str], removed_concepts: list[str] | None = None) -> np.ndarray:
        return self.score_pairs([(reference_paths, modification_text, p) for p in candidate_paths])

    def memory(self) -> list[dict[str, float]]:
        return self.engine.apply_model(worker_memory)
