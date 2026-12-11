"""Compare a local vLLM reranker with an existing frozen Hugging Face pilot."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from pipeline_lab.assets import resolve_snapshot, file_sha
from pipeline_lab.run import read, save, load_data, verify_dataset, verify_source
from pipeline_lab.progress import show_progress
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.vllm_reranker import VLLMReranker


def compare_scores(reference: list[dict[str, Any]], actual: list[dict[str, Any]]) -> dict[str, Any]:
    if [(r['query_id'], r['ids']) for r in reference] != [(r['query_id'], r['ids']) for r in actual]:
        raise ValueError('Backend comparison must use identical ordered query/candidate inputs')
    left = np.asarray([r['probs'] for r in reference], dtype=np.float64)
    right = np.asarray([r['probs'] for r in actual], dtype=np.float64)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Invalid backend scores')
    return {'score_mean_absolute_difference': float(np.abs(left - right).mean()),
            'score_max_absolute_difference': float(np.abs(left - right).max()),
            'raw_score_top1_agreement': float((left.argmax(1) == right.argmax(1)).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.work_dir
    if (out / 'vllm.result.json').exists():
        raise FileExistsError('Use a fresh pilot; do not overwrite measured backend results')
    verify_source(out)
    cfg = yaml.safe_load((out / 'suite.yaml').read_text(encoding='utf-8'))
    selection = read(out / 'selection.json')
    ds = load_data(Path(selection['data_dir']))
    verify_dataset(ds, selection['dataset_sha256'])
    reference = read(out / 'bge.result.json')
    rows = read(out / 'bge.retrieval.json')['rows']
    inputs = {name: file_sha(out / name) for name in ('bge.result.json', 'bge.retrieval.json')}
    if reference['query_ids'] != selection['query_ids'] or [r['query_id'] for r in rows] != selection['query_ids']:
        raise ValueError('Incomplete or reordered reference pilot')
    if reference['model_mode']['fallback_mode'] or [(r['query_id'],r['ids']) for r in reference['rerank_scores']] != [(r['query_id'],r['ids']) for r in rows]:
        raise ValueError('Reference must be non-fallback and use the frozen candidate order')
    queries = {q.query_id: q for q in ds.queries}
    paths = {c.image_id: c.image_path for c in ds.corpus}
    spec = cfg['reranker']
    audit = PipelineComplianceAuditor()
    for component in read(out / 'bge.retrieval.json')['audit']['components']:
        audit.add_audited_component(component)
    # Guard the full original checkpoint budget before initializing the converted worker.
    if audit.total_parameters + spec['parameters'] > audit.MAX_BUDGET:
        raise ValueError('Original BGE/reranker checkpoint combination exceeds 4B')
    engine = VLLMReranker(resolve_snapshot(spec), spec, cfg['vllm'])
    audit.add_audited_component({'role': 'vllm_reranker', 'model_name': spec['id'],
        'license': spec['license'], 'parameters': engine.parameter_count,
        'counted_mode': 'exact_pytorch', 'dtype': 'bfloat16'})
    audit.verify_all()
    items = [(row['query_id'], image_id) for row in rows for image_id in row['ids']]

    def score(chunk: list[tuple[str, str]]) -> np.ndarray:
        return engine.score_pairs([(queries[qid].reference_paths, queries[qid].modification_text,
                                    paths[cid]) for qid, cid in chunk])

    print('[vllm warmup] START one real multimodal forward', flush=True)
    score(items[:1])
    print('[vllm warmup] COMPLETE; starting measured requests', flush=True)
    started = time.perf_counter()
    values, memory = [], []
    chunk_size = cfg['vllm']['request_chunk_size']
    processed_images = 0
    total_images = sum(1 + len(queries[qid].reference_paths) for qid, _ in items)
    for start in range(0, len(items), chunk_size):
        chunk = items[start:start + chunk_size]
        print(f'[vllm batch] START pairs={start}/{len(items)} request_chunk={len(chunk)}; engine schedules sub-batches', flush=True)
        values.extend(score(chunk).tolist())
        processed_images += sum(1 + len(queries[qid].reference_paths) for qid, _ in chunk)
        snapshot = engine.memory()
        memory.append(snapshot)
        print('[vllm worker VRAM]', snapshot, flush=True)
        show_progress('vllm', len(values), len(items), started, 'pairs', include_cuda=False,
                      queries_completed=len(values) // cfg['pool_size'],
                      image_occurrences=f'{processed_images}/{total_images}',
                      memory_scope='vllm worker samples above; no parent CUDA statistics')
        save(out / 'vllm.partial.json', {'pairs_completed': len(values), 'pairs_total': len(items),
             'model_mode': {'valid_for_submission': False}, 'worker_memory_samples': memory})
    wall = time.perf_counter() - started
    predictions, raw = [], []
    cursor = 0
    for row in rows:
        probs = np.asarray(values[cursor:cursor + len(row['ids'])], dtype=np.float32)
        cursor += len(probs)
        s1 = np.asarray(row['scores'], dtype=np.float32)
        s1 = (s1 - s1.min()) / max(float(np.ptp(s1)), 1e-8)
        order = np.argsort(-((1 - cfg['fusion_alpha']) * s1 + cfg['fusion_alpha'] * probs), kind='stable')
        predictions.append(QueryPrediction(row['query_id'], [row['ids'][i] for i in order]))
        raw.append({'query_id': row['query_id'], 'ids': row['ids'], 'probs': probs.tolist()})
    qrels = {qid: ds.qrels[qid] for qid in selection['query_ids']}
    verify_source(out)
    if any(file_sha(out / name) != sha for name, sha in inputs.items()):
        raise ValueError('Reference results or candidate cache changed during vLLM inference')
    metrics = evaluate_predictions(predictions, qrels)
    comparison = compare_scores(reference['rerank_scores'], raw)
    comparison.update(hf_metrics=reference['metrics'], vllm_metrics=metrics,
        fused_top1_agreement=float(np.mean([a['ranked_image_ids'][0] == b.ranked_image_ids[0]
            for a, b in zip(reference['predictions'], predictions)])),
        status='experimental_pilot_no_automatic_promotion')
    hf_profile = reference['rerank_profiling']
    hf_rate = len(items) / hf_profile['inference_wall_seconds']
    comparison['performance'] = {
        'hf_pairs_per_second': hf_rate, 'vllm_pairs_per_second': len(items) / wall,
        'vllm_over_hf_throughput_ratio': (len(items) / wall) / hf_rate,
        'hf_inference_peak_allocated_gib': hf_profile['memory_footprint']['peak_gpu_vram_mb'] / 1024,
        'vllm_worker_peak_allocated_gib_including_init_warmup': max(
            sample['peak_allocated_gib'] for batch in memory for sample in batch),
        'limitations': 'HF then vLLM, different cache/kernel/runtime overhead; worker peaks include initialization. Not a controlled repeated latency study.'}
    save(out / 'vllm.result.json', {'metrics': metrics, 'rerank_scores': raw,
        'predictions': [{'query_id': p.query_id, 'ranked_image_ids': p.ranked_image_ids} for p in predictions],
        'parameter_audit': audit.to_dict(), 'parameter_count_source': 'vllm_worker/apply_model/model.parameters',
        'reference_input_sha256': inputs, 'original_checkpoint_budget':
            read(out / 'bge.retrieval.json')['audit']['total_parameters'] + spec['parameters'],
        'inference_wall_seconds': wall, 'pairs_per_second': len(items) / wall,
        'worker_memory_samples': memory, 'memory_scope': 'worker peaks include engine initialization/warmup; samples are not a device-utilization timeline',
        'engine_config': cfg['vllm'], 'packages': {name: importlib.metadata.version(name)
            for name in ['vllm', 'torch', 'transformers', 'numpy', 'qwen-vl-utils']},
        'model_mode': {'fallback_mode': False, 'valid_for_submission': False, 'reason': 'experimental backend pilot'},
        'comparison': comparison})
    save(out / 'backend_comparison.json', comparison)
    print('[backend comparison]', json.dumps(comparison), flush=True)


if __name__ == '__main__':
    main()
