"""Training-only masks, native-preserving composition and full-gallery evaluation."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from src.data.schemas import DatasetSplitGuard, QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.training.student_ablation import gallery_loss, paired_summary, query_scores


def feature_tensors(arrays: dict[str, np.ndarray], metadata: dict[str, Any], device: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    image_index = {image_id: i for i, image_id in enumerate(metadata['image_ids'])}
    if (arrays['images'].shape[0] != len(metadata['image_ids'])
            or arrays['texts'].shape[0] != len(metadata['queries'])
            or arrays['beta'].shape != (len(metadata['queries']),)
            or metadata['query_ids'] != [q['query_id'] for q in metadata['queries']]
            or any(len(q['reference_ids']) != 1 for q in metadata['queries'])
            or any(not np.isfinite(value).all() for value in arrays.values())):
        raise ValueError('Invalid single-reference feature inventory')
    raw_images = torch.as_tensor(arrays['images'], device=device, dtype=torch.float32)
    raw_texts = torch.as_tensor(arrays['texts'], device=device, dtype=torch.float32)
    return {'raw_images': raw_images, 'raw_texts': raw_texts,
            'images': F.normalize(raw_images, dim=-1), 'texts': F.normalize(raw_texts, dim=-1),
            'beta': torch.as_tensor(arrays['beta'], device=device, dtype=torch.float32),
            'refs': torch.tensor([image_index[q['reference_ids'][0]] for q in metadata['queries']], device=device)}


def compose(head: Any, features: dict[str, Any], indices: Any) -> tuple[Any, Any]:
    import torch.nn.functional as F
    refs = features['refs'][indices]
    raw = features['raw_images'][refs] + features['raw_texts'][indices]
    native = F.normalize(raw, dim=-1)
    output = native if head is None else head(features['images'][refs].unsqueeze(1),
        features['texts'][indices], raw, features['beta'][indices])
    return output, native


def training_targets(metadata: dict[str, Any], partition: dict[str, Any], device: str) -> tuple[Any, Any]:
    """Original targets only; exclude reference, ambiguous and duplicate-byte aliases."""
    import torch
    DatasetSplitGuard.assert_no_eval_overlap('CIRR residual feature training', metadata['image_ids'])
    if metadata['image_ids'] != partition['image_ids'] or metadata['query_ids'] != partition['query_ids']:
        raise ValueError('Training features do not match the reserved partition')
    ids = metadata['image_ids']
    index = {iid: i for i, iid in enumerate(ids)}
    targets = torch.zeros((len(metadata['queries']), len(ids)), device=device)
    excluded = torch.zeros_like(targets, dtype=torch.bool)
    hashes = partition['image_sha256']
    aliases: dict[str, list[int]] = defaultdict(list)
    for i, iid in enumerate(ids):
        aliases[hashes[iid]].append(i)
    for qi, query in enumerate(metadata['queries']):
        positives = set(query['positive_ids'])
        if not positives or not positives <= set(index) or positives & set(query['reference_ids']):
            raise ValueError('Missing/invalid original training positives')
        for iid in positives:
            targets[qi, index[iid]] = 1.0 / len(positives)
        ambiguous = set(partition['soft_target_ids'].get(query['query_id'], [])) - positives
        for iid in set(query['reference_ids']) | ambiguous | positives:
            for alias in aliases[hashes[iid]]:
                if ids[alias] not in positives:
                    excluded[qi, alias] = True
    return targets, excluded


def objective(output: Any, native: Any, gallery: Any, targets: Any,
              excluded: Any, temperature: float, regularization_weight: float) -> tuple[Any, Any, Any]:
    retrieval = gallery_loss(output, gallery, targets, excluded, temperature)
    # Half squared unit-vector distance equals 1-cosine, without cancellation near zero.
    drift = ((output - native).square().sum(dim=-1) * 0.5).mean()
    return retrieval + regularization_weight * drift, retrieval, drift


def evaluate(head: Any, features: dict[str, Any], metadata: dict[str, Any],
             qrels: dict[str, Any], batch_size: int, label: str) -> dict[str, Any]:
    import time
    import torch
    from pipeline_lab.progress import show_progress
    from src.evaluation.profiler import SystemProfiler
    if head is not None:
        head.eval()
    profiler = SystemProfiler()
    profiler.start_session()
    ids = metadata['image_ids']
    image_index = {iid: i for i, iid in enumerate(ids)}
    predictions = []
    per_query: dict[str, list[float]] = defaultdict(list)
    drift_sum = 0.0
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(metadata['queries']), batch_size):
            if features['images'].is_cuda:
                torch.cuda.synchronize()
            before = time.perf_counter()
            idx = torch.arange(start, min(start + batch_size, len(metadata['queries'])), device=features['images'].device)
            vectors, native = compose(head, features, idx)
            if not torch.isfinite(vectors).all() or not torch.isfinite(native).all():
                raise ValueError('Nonfinite validation vectors')
            drift_sum += float(((vectors - native).square().sum(-1) * 0.5).sum())
            scores = (vectors @ features['images'].T).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite validation scores')
            for row, qi in enumerate(idx.tolist()):
                query = metadata['queries'][qi]
                for ref in query['reference_ids']:
                    scores[row, image_index[ref]] = -np.inf
                limit = min(50, len(ids) - len(set(query['reference_ids'])))
                order = np.argsort(-scores[row], kind='stable')[:limit]
                ranking = [ids[i] for i in order]
                predictions.append(QueryPrediction(query['query_id'], ranking))
                for key, value in query_scores(ranking, set(query['positive_ids'])).items():
                    per_query[key].append(value)
            if features['images'].is_cuda:
                torch.cuda.synchronize()
            # Explicit amortized batch timing, not serial per-query latency.
            elapsed = (time.perf_counter() - before) * 1000 / len(idx)
            for _ in idx:
                profiler.record_query(elapsed)
            show_progress(label, len(predictions), len(metadata['queries']), started, 'queries')
    profiling = profiler.end_session()
    profiling['latency_semantics'] = 'amortized cached-feature batch time/query; excludes backbone encoding; not serial online latency'
    profiling['memory_scope'] = 'head and cached train/val tensors/masks resident; backbone unloaded; not production serving memory'
    return {'metrics': evaluate_predictions(predictions, qrels),
            'predictions': [{'query_id': p.query_id, 'ranked_image_ids': p.ranked_image_ids} for p in predictions],
            'per_query': {key: np.asarray(values) for key, values in per_query.items()},
            'mean_native_drift': drift_sum / len(predictions), 'profiling': profiling}


def paired_comparison(baseline: list[dict[str, np.ndarray]], candidate: list[dict[str, np.ndarray]],
                      groups: list[str], repeats: int, seed: int) -> dict[str, Any]:
    result = paired_summary(baseline, candidate, groups, repeats, seed)
    result['candidate_mean_seed_score'] = result.pop('teacher_mean_seed_score')
    return result
