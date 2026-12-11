"""Pool controls, shared-pair accounting and label-independent replay, no GPU."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import yaml

from pipeline_lab.candidate_pools import build_arms, replay, shared_rows, validate_config
from src.data.schemas import PinPointTrainingViolationError, RelevanceJudgment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark_candidate_pools import main, replay_run, score


def toy() -> tuple[dict, dict]:
    cfg = yaml.safe_load((ROOT / 'configs/kaggle/candidate_pools_rtx6000.yaml').read_text())
    cfg.update(pool_size=4, output_k=2)
    for arm in cfg['candidate_arms'].values():
        arm['per_model_k'] //= 25
        arm['max_candidates'] //= 25
    retrieval = {'bge': [{'query_id': 'q', 'ids': list('abcd'), 'scores': [0.9, 0.8, 0.7, 0.6]}],
                 'clipstral': [{'query_id': 'q', 'ids': list('ebfg'), 'scores': [0.9, 0.8, 0.7, 0.6]}]}
    return cfg, retrieval


class TestCandidatePools(unittest.TestCase):
    def test_pool_union_keeps_target_rrf_cut_loses_and_scores_each_pair_once(self) -> None:
        cfg, retrieved = toy()
        arms = build_arms(cfg, retrieved)
        self.assertEqual(arms['bge50'][0]['ids'], list('ab'))
        self.assertEqual(arms['rrf50'][0]['ids'], list('ba'))
        self.assertEqual(set(arms['union100'][0]['ids']), set('abe'))
        shared = shared_rows(arms)
        self.assertEqual(shared[0]['ids'], list('abcde'))
        raw = [{'query_id': 'q', 'ids': list('abcde'), 'probs': [0.2, 0.1, 0.3, 0.4, 0.9]}]
        report = replay(arms, raw, {'q': RelevanceJudgment('q', {'e'}, set())}, cfg)
        self.assertEqual(report['unique_scored_pairs'], 5)
        self.assertEqual(report['independent_arm_pairs'], 11)
        self.assertEqual(report['avoided_duplicate_pairs'], 6)
        self.assertEqual(len(report['results']), 16)
        selected = {r['arm']: r for r in report['results'] if r['alpha'] == 1.0}
        self.assertEqual(selected['union100']['predictions'][0]['ranked_image_ids'], ['e', 'a'])
        self.assertEqual(selected['union100']['recall_at_entire_pool'], 1.0)
        self.assertEqual(selected['bge100']['recall_at_entire_pool'], 0.0)
        self.assertEqual(selected['union100']['metrics']['Recall@1'], 1.0)
        self.assertTrue(all(len(r['predictions'][0]['ranked_image_ids']) == 2 for r in report['results']))
        self.assertFalse(report['automatic_promotion'])

    def test_query_ids_are_part_of_deduplication_key(self) -> None:
        cfg, retrieved = toy()
        for rows in retrieved.values():
            rows.append({**rows[0], 'query_id': 'other'})
        shared = shared_rows(build_arms(cfg, retrieved))
        self.assertEqual([row['query_id'] for row in shared], ['q', 'other'])
        self.assertEqual(sum(len(row['ids']) for row in shared), 10)

    def test_labels_cannot_change_any_replayed_ranking(self) -> None:
        cfg, retrieved = toy()
        arms = build_arms(cfg, retrieved)
        raw = [{'query_id': 'q', 'ids': list('abcde'), 'probs': [0.2, 0.1, 0.3, 0.4, 0.9]}]
        a = replay(arms, raw, {'q': RelevanceJudgment('q', {'e'}, {'b'})}, cfg)
        b = replay(arms, raw, {'q': RelevanceJudgment('q', {'a'}, {'e'})}, cfg)
        self.assertEqual([r['predictions'] for r in a['results']], [r['predictions'] for r in b['results']])

    def test_corrupt_missing_or_reordered_scores_fail(self) -> None:
        cfg, retrieved = toy()
        arms = build_arms(cfg, retrieved)
        raw = [{'query_id': 'q', 'ids': list('abcde'), 'probs': [0.2, 0.1, 0.3, 0.4, 0.9]}]
        qrels = {'q': RelevanceJudgment('q', {'e'}, set())}
        cases = [[], [{**raw[0], 'ids': list('bacde')}], [{**raw[0], 'probs': [0.1]}],
                 [{**raw[0], 'probs': [0., 0., 0., 0., float('nan')]}],
                 [{**raw[0], 'probs': [0., 0., 0., 0., 1.1]}]]
        for bad in cases:
            with self.assertRaises(ValueError):
                replay(arms, bad, qrels, cfg)

    def test_invalid_union_cut_and_changed_query_mapping_fail(self) -> None:
        cfg, retrieved = toy()
        cfg['candidate_arms']['union100']['max_candidates'] = 2
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg, retrieved = toy()
        retrieved['clipstral'][0]['query_id'] = 'wrong'
        with self.assertRaises(ValueError):
            build_arms(cfg, retrieved)
        cfg, retrieved = toy()
        retrieved['bge'][0]['ids'] = list('aabc')
        with self.assertRaises(ValueError):
            build_arms(cfg, retrieved)

    def test_changed_cache_receipt_stops_before_loading_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'shared_pair_scores.json').write_text('{}')
            (out / 'score_cache_receipt.json').write_text(json.dumps({'sha256': {'shared_pair_scores.json': 'wrong'}}))
            with patch('benchmark_candidate_pools.inputs') as loader:
                with self.assertRaises(ValueError):
                    replay_run(out, Path('data'))
                loader.assert_not_called()

    def test_pinpoint_entrypoint_fails_before_reading_config(self) -> None:
        with patch.object(sys, 'argv', ['benchmark_candidate_pools', '--data-dir', 'data/pinpoint', '--output-dir', 'unused']), \
             patch('benchmark_candidate_pools.yaml.safe_load') as cfg:
            with self.assertRaises(PinPointTrainingViolationError):
                main()
            cfg.assert_not_called()

    def test_model_budget_unchanged_by_pool_or_alpha_count(self) -> None:
        from pipeline_lab.run import audit_specs
        cfg = yaml.safe_load((ROOT / 'configs/kaggle/candidate_pools_rtx6000.yaml').read_text())
        validate_config(cfg)
        self.assertEqual(audit_specs(cfg, ['bge']).total_parameters, 2555148545)
        self.assertEqual(audit_specs(cfg, ['bge', 'clipstral']).total_parameters, 3796768770)
        self.assertEqual(cfg['query_limit'], 128)
        self.assertEqual(cfg['output_k'], 50)

    def test_shared_score_and_cpu_replay_phases_preserve_audit_and_receipt(self) -> None:
        cfg, retrieved = toy()
        arms = build_arms(cfg, retrieved)
        raw = [{'query_id': 'q', 'ids': list('abcde'), 'probs': [0.2, 0.1, 0.3, 0.4, 0.9]}]
        ds = SimpleNamespace(corpus=[SimpleNamespace(image_id=i, image_path=i + '.png') for i in 'abcdefg'],
                             queries=[SimpleNamespace(query_id='q')], qrels={'q': RelevanceJudgment('q', {'e'}, set())})
        queries = [SimpleNamespace(query_id='q', reference_paths=['ref.png'], modification_text='edit')]
        def component(name, spec):
            return {'role': name, 'model_name': spec['id'], 'license': spec['license'],
                    'parameters': spec['parameters'], 'counted_mode': 'exact_pytorch', 'dtype': cfg['dtype']}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'suite.yaml').write_text(yaml.safe_dump(cfg))
            (out / 'selection.json').write_text(json.dumps({'query_ids': ['q']}))
            for name, rows in retrieved.items():
                (out / f'{name}.retrieval.json').write_text(json.dumps({'rows': rows,
                    'audit': {'components': [component(name, cfg['models'][name])]}, 'indexing_seconds': 1.0, 'profiling': {}}))
            with patch('benchmark_candidate_pools.inputs', return_value=(cfg, ds, queries, arms)), \
                 patch('benchmark_candidate_pools.resolve_snapshot', return_value='/pinned/local'), \
                 patch('benchmark_candidate_pools.verify_source'), patch('benchmark_candidate_pools.sync'), \
                 patch('src.models.reranker.CrossModalReranker') as factory, \
                 patch('benchmark_candidate_pools.rerank_mixed', return_value=([], raw, {'inference_wall_seconds': 1.0})) as mixed:
                model = factory.return_value
                model.using_fallback = False
                model.torch_module = SimpleNamespace(parameters=lambda: iter([
                    SimpleNamespace(numel=lambda: cfg['reranker']['parameters'])]))
                score(out, Path('data'))
                self.assertEqual(mixed.call_count, 1)
                self.assertEqual(mixed.call_args.args[2][0]['ids'], list('abcde'))
                self.assertEqual(model.score_candidates.call_count, 1)  # warmup, separate from measured pairs
                replay_run(out, Path('data'))
            report = json.loads((out / 'comparison.json').read_text())
            self.assertTrue(report['complete'])
            self.assertEqual(report['shared_job_audit']['total_parameters'], 3796768770)
            self.assertEqual(len(list((out / 'replays').glob('*.json'))), 16)
            stage1 = [r for r in report['results'] if r['arm'] == 'bge50' and r['alpha'] == 0][0]
            self.assertEqual(stage1['audit']['total_parameters'], 427616513)
            self.assertEqual(stage1['rerank_pairs_if_run_independently'], 0)
            with self.assertRaises(FileExistsError):
                replay_run(out, Path('data'))


if __name__ == '__main__':
    unittest.main()
