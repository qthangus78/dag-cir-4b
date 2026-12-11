"""Candidate-budget ablations and label-independent score-cache replay."""
from __future__ import annotations

from typing import Any

import numpy as np

from pipeline_lab.run import rrf
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions, recall_at_k


def validate_config(cfg: dict[str, Any]) -> None:
    if not 1 <= cfg['output_k'] <= 50:
        raise ValueError('Output K must be 1..50')
    alphas = cfg['replay_alphas']
    if not alphas or len(set(alphas)) != len(alphas) or any(not np.isfinite(a) or not 0 <= a <= 1 for a in alphas):
        raise ValueError('Need unique finite fusion weights in [0,1]')
    if cfg['fusion_alpha'] not in alphas:
        raise ValueError('Include the locked baseline alpha')
    for arm in cfg['candidate_arms'].values():
        models, k, cap = arm['models'], arm['per_model_k'], arm['max_candidates']
        if (not models or len(set(models)) != len(models) or any(m not in cfg['models'] for m in models)
                or type(k) is not int or type(cap) is not int or k < cfg['output_k'] or k > cfg['pool_size']
                or cap < cfg['output_k']):
            raise ValueError('Invalid candidate budget/models')
        if arm['mode'] == 'single':
            if len(models) != 1 or cap != k:
                raise ValueError('Single retriever must keep its declared Top-K')
        elif arm['mode'] == 'union':
            if cap != len(models) * k:
                raise ValueError('Union must retain every unique source candidate; no hidden cut')
        elif arm['mode'] != 'rrf' or cap > len(models) * k:
            raise ValueError('Unknown candidate mode or impossible RRF budget')


def validate_row(row: dict[str, Any], expected: int | None = None) -> None:
    scores = np.asarray(row['scores'], dtype=np.float32)
    if (len(set(row['ids'])) != len(row['ids']) or scores.shape != (len(row['ids']),)
            or not np.isfinite(scores).all() or (expected is not None and len(row['ids']) != expected)):
        raise ValueError('Incomplete, duplicate or nonfinite retrieval row')


def build_arms(cfg: dict[str, Any], retrieval: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    validate_config(cfg)
    expected_queries: list[str] | None = None
    for rows in retrieval.values():
        qids = [r['query_id'] for r in rows]
        if len(set(qids)) != len(qids) or (expected_queries is not None and qids != expected_queries):
            raise ValueError('Retriever query order differs')
        expected_queries = qids
        for row in rows:
            validate_row(row, cfg['pool_size'])
    arms = {}
    for name, spec in cfg['candidate_arms'].items():
        sources = [[{'query_id': row['query_id'], 'ids': row['ids'][:spec['per_model_k']],
                     'scores': row['scores'][:spec['per_model_k']]} for row in retrieval[model]]
                   for model in spec['models']]
        if spec['mode'] == 'single':
            arms[name] = sources[0]
        else:
            arms[name] = [rrf(list(rows), cfg['rrf_constant'], spec['max_candidates']) for rows in zip(*sources, strict=True)]
        for row in arms[name]:
            if not cfg['output_k'] <= len(row['ids']) <= spec['max_candidates']:
                raise ValueError('Candidate arm outside the declared budget')
    return arms


def shared_rows(arms: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Deduplicate (query,candidate), never candidate IDs across different queries."""
    values = list(arms.values())
    result = []
    for rows in zip(*values, strict=True):
        if len({r['query_id'] for r in rows}) != 1:
            raise ValueError('Candidate arm query order differs')
        ids = list(dict.fromkeys(iid for row in rows for iid in row['ids']))
        # Scores only satisfy the scorer's journal layout; replay uses each arm's true prior.
        result.append({'query_id': rows[0]['query_id'], 'ids': ids, 'scores': [0.0] * len(ids)})
    return result


def replay(arms: dict[str, list[dict[str, Any]]], raw: list[dict[str, Any]],
           qrels: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute every predeclared arm/alpha. Labels affect metrics only, never scoring."""
    shared = shared_rows(arms)
    if [r['query_id'] for r in raw] != [r['query_id'] for r in shared] or set(qrels) != {r['query_id'] for r in shared}:
        raise ValueError('Incomplete query coverage in score cache or qrels')
    lookup = {}
    for scored, required in zip(raw, shared, strict=True):
        probs = np.asarray(scored['probs'], dtype=np.float32)
        if (scored['ids'] != required['ids'] or probs.shape != (len(required['ids']),)
                or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()):
            raise ValueError('Invalid shared score cache')
        lookup[scored['query_id']] = dict(zip(scored['ids'], probs, strict=True))
    outputs = []
    for name, rows in arms.items():
        counts = [len(r['ids']) for r in rows]
        for alpha in cfg['replay_alphas']:
            predictions = []
            for row in rows:
                prior = np.asarray(row['scores'], dtype=np.float32)
                prior = (prior - prior.min()) / max(float(np.ptp(prior)), 1e-8)
                probabilities = np.asarray([lookup[row['query_id']][iid] for iid in row['ids']], dtype=np.float32)
                score = (1 - alpha) * prior + alpha * probabilities
                order = np.argsort(-score, kind='stable')[:cfg['output_k']]
                predictions.append(QueryPrediction(row['query_id'], [row['ids'][int(i)] for i in order]))
            outputs.append({'arm': name, 'alpha': alpha, 'metrics': evaluate_predictions(predictions, qrels),
                            'predictions': [{'query_id': p.query_id, 'ranked_image_ids': p.ranked_image_ids} for p in predictions],
                            'candidate_pool_pairs': sum(counts),
                            'rerank_pairs_if_run_independently': sum(counts) if alpha > 0 else 0,
                            'candidates_min_mean_max': [min(counts), float(np.mean(counts)), max(counts)],
                            'recall_at_entire_pool': float(np.mean([recall_at_k(r['ids'], qrels[r['query_id']].positive_ids,
                                                                                 len(r['ids'])) for r in rows])),
                            'model_mode': {'fallback_mode': False, 'valid_for_submission': False}})
    unique_pairs = sum(len(r['ids']) for r in shared)
    separate_pairs = sum(len(r['ids']) for rows in arms.values() for r in rows)
    return {'complete': True, 'results': outputs, 'unique_scored_pairs': unique_pairs,
            'independent_arm_pairs': separate_pairs, 'avoided_duplicate_pairs': separate_pairs - unique_pairs,
            'automatic_promotion': False, 'model_mode': {'fallback_mode': False, 'valid_for_submission': False},
            'limitations': 'CIRR val already seen; alpha replay is validation tuning. RRF/cosine priors differ. '
                           'Pool100 versus pool50 changes compute budget. Shared-cache timings are not per-arm online latency.'}
