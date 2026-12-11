"""Contracts for the next offline depth and online residual/reranker experiments."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'kaggle'), str(ROOT / 'kaggle/shared')]

from benchmark_residual_qwen import candidate_rows, checked_checkpoint, launch, main, merge_shards, retrieve, score_worker
from build_next_notebooks import RTX_PATH, T4_PATH, rtx_notebook, t4_notebook, t4_payload
from ensemble_runtime import execute
from residual_qwen_runtime import prepare_input_data
from src.data.schemas import PinPointTrainingViolationError, RelevanceJudgment
from src.models.native_residual_dag import build_native_residual_dag
from src.models.param_auditor import PipelineComplianceAuditor
from run_native_residual_ablation import state_sha


class TestNextNotebooks(unittest.TestCase):
    def test_t4_reuses_existing_cirr_input_and_rejects_changed_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            component = root / 'cirr_dataset'
            files = {}
            for split in ('train', 'val'):
                for name in (f'image_splits/split.rc2.{split}.json', f'captions/cap.rc2.{split}.json'):
                    relative = 'CIRR/' + name
                    path = component / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'{}')
                    files[relative] = {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}
            manifest = {'format_version': 2, 'kind': 'cirr-dataset', 'contains_pinpoint': False,
                        'splits': {'train': {'purpose': 'training'}, 'val': {'purpose': 'evaluation_only'}}, 'files': files}
            (component / 'component_manifest.json').write_text(json.dumps(manifest))
            with patch('residual_qwen_runtime.locate_component', return_value=component):
                selected = prepare_input_data(root, root / 'work', root / 'logs')
                self.assertEqual(selected, component / 'CIRR')
                receipt = json.loads((root / 'logs/data_source.json').read_text())
                self.assertFalse(receipt['mirror_downloaded'])
                (component / 'CIRR/captions/cap.rc2.train.json').write_bytes(b'[]')
                with self.assertRaises(ValueError):
                    prepare_input_data(root, root / 'work', root / 'logs')

    def test_t4_missing_input_fails_before_install_or_download(self) -> None:
        from residual_qwen_runtime import execute as t4_execute
        with tempfile.TemporaryDirectory() as tmp, \
             patch('residual_qwen_runtime.prepare_input_data', side_effect=ValueError('Attach CIRR Dataset')), \
             patch('residual_qwen_runtime.install_overlay') as install, \
             patch('residual_qwen_runtime.run_child') as child:
            with self.assertRaises(ValueError):
                t4_execute(Path(tmp), Path(tmp) / 'logs', 128)
            install.assert_not_called()
            child.assert_not_called()

    def test_active_notebooks_match_source_and_code_compiles(self) -> None:
        for path, value in ((RTX_PATH, rtx_notebook()), (T4_PATH, t4_notebook())):
            self.assertEqual(value, json.loads(path.read_text(encoding='utf-8')))
            for item in value['cells']:
                if item['cell_type'] == 'code':
                    compile(''.join(item['source']), '<next-notebook>', 'exec')
        self.assertIn("EXPERIMENT = 'bge-depth'", ''.join(rtx_notebook()['cells'][1]['source']))
        self.assertIn('QUERY_LIMIT = 128', ''.join(t4_notebook()['cells'][1]['source']))

    def test_t4_payload_contains_current_entrypoints_and_no_data_or_weights(self) -> None:
        payload = t4_payload()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in ('scripts/benchmark_residual_qwen.py', 'scripts/run_native_residual_ablation.py',
                         'kaggle/shared/residual_qwen_runtime.py', 'configs/audits/cirr_train_group_audit_v1.json'):
                self.assertEqual(archive.read(name), (ROOT / name).read_bytes())
            self.assertTrue(all(not n.startswith(('data/', 'outputs/', 'checkpoints/')) for n in archive.namelist()))
            self.assertTrue(all(not n.endswith(('.pt', '.safetensors', '.env')) for n in archive.namelist()))
        self.assertIn(hashlib.sha256(payload).hexdigest(), ''.join(t4_notebook()['cells'][3]['source']))

    def test_t4_bootstrap_extracts_verified_current_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scope = {'Path': Path, 'RUN_WORK': Path(tmp), 'LOGS': Path(tmp), 'hashlib': hashlib, 'zipfile': zipfile}
            exec(''.join(t4_notebook()['cells'][3]['source']), scope)
            self.assertEqual((scope['CODE'] / 'scripts/benchmark_residual_qwen.py').read_bytes(),
                             (ROOT / 'scripts/benchmark_residual_qwen.py').read_bytes())

    def test_full_rtx_only_needs_bge_runtime_and_no_clipstral_extra(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            located, calls = [], []
            def locate(inputs, work, kind):
                located.append(kind)
                return root / kind
            with patch('ensemble_runtime.locate_component', side_effect=locate), \
                 patch('ensemble_runtime.verify_component'), patch('ensemble_runtime.read_manifest'), \
                 patch('ensemble_runtime.install_retrieval_overlay', return_value={'PYTHONPATH': str(ROOT)}), \
                 patch('ensemble_runtime.preflight'), \
                 patch('ensemble_runtime.run_child', side_effect=lambda c, e, l: calls.append(c)):
                execute('offline', root, root / 'logs', 0, 'bge-depth')
            self.assertEqual(located, ['cirr-runtime', 'cirr-dataset'])
            cfg = yaml.safe_load((root / 'experiment.yaml').read_text())
            self.assertEqual(set(cfg['models']), {'bge'})
            self.assertEqual(set(cfg['candidate_arms']), {'bge50', 'bge100'})
            self.assertEqual(cfg['replay_alphas'], [0.0, 0.68])
            self.assertEqual(cfg['models']['bge']['runtime_key'], 'bge')
            self.assertIn('benchmark_candidate_pools.py', calls[-1][2])

    def test_candidates_preserve_stable_ties_and_exclude_reference(self) -> None:
        queries = [SimpleNamespace(query_id='q', reference_ids=['ref'])]
        row = candidate_rows(np.array([[1., .5, .5, .4]]), ['ref', 'a', 'b', 'c'], queries, 2)[0]
        self.assertEqual(row, {'query_id': 'q', 'ids': ['a', 'b'], 'scores': [.5, .5]})
        with self.assertRaises(ValueError):
            candidate_rows(np.array([[1., np.nan]]), ['ref', 'a'], queries, 1)
        with self.assertRaises(ValueError):
            candidate_rows(np.ones((1, 2)), ['ref', 'a'], queries, 2)

    def test_depth_replay_writes_paired_group_ci_and_per_query_arrays(self) -> None:
        from benchmark_candidate_pools import replay_run
        cfg = {'models': {'bge': {}}, 'candidate_arms': {'bge50': {'models': ['bge']}, 'bge100': {'models': ['bge']}},
               'replay_alphas': [0., .68], 'output_k': 1, 'bootstrap_samples': 20, 'bootstrap_seed': 419}
        queries = [SimpleNamespace(query_id='q', reference_ids=['ref'])]
        arms = {'bge50': [{'query_id': 'q', 'ids': ['pos'], 'scores': [1.]}],
                'bge100': [{'query_id': 'q', 'ids': ['pos', 'neg'], 'scores': [1., 0.]}]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'captions').mkdir()
            (out / 'captions/cap.rc2.val.json').write_text('[{"pairid":"q"}]')
            (out / 'image.png').write_bytes(b'image')
            ds = SimpleNamespace(root_dir=out, queries=queries,
                corpus=[SimpleNamespace(image_id='ref', image_path=str(out / 'image.png'))],
                qrels={'q': RelevanceJudgment('q', {'pos'}, {'neg'})})
            (out / 'score_cache_receipt.json').write_text('{"sha256":{}}')
            (out / 'bge.retrieval.json').write_text('{"indexing_seconds":0,"profiling":{}}')
            (out / 'shared_pair_scores.json').write_text(json.dumps({
                'rows': [{'query_id': 'q', 'ids': ['pos', 'neg'], 'probs': [.9, .1]}],
                'model_mode': {'fallback_mode': False}, 'reranker_component': {'counted_mode': 'exact_pytorch'},
                'profiling': {}, 'audit': {}}))
            with patch('benchmark_candidate_pools.inputs', return_value=(cfg, ds, queries, arms)), \
                 patch('benchmark_candidate_pools.model_audit', return_value={'compliant': True}), \
                 patch('src.data.group_holdout.components', return_value={'ref': 'g'}):
                replay_run(out, out)
            report = json.loads((out / 'comparison.json').read_text())
            for alpha in (0., .68):
                comparison = report['comparisons'][f'bge100_vs_bge50_alpha{alpha:g}']
                self.assertEqual(comparison['delta_of_seed_averaged_metrics'], 0.)
                self.assertEqual(comparison['group_bootstrap_95pct'], [0., 0.])
            self.assertEqual(len(list((out / 'replays').glob('*_per_query.npz'))), 4)

    def test_merge_reorders_shards_and_rejects_missing_duplicate_wrong_mapping(self) -> None:
        required = [{'query_id': 'q1', 'ids': ['a', 'b']}, {'query_id': 'q2', 'ids': ['c']}]
        one = {'query_id': 'q1', 'ids': ['a', 'b'], 'probs': [.1, .9]}
        two = {'query_id': 'q2', 'ids': ['c'], 'probs': [.5]}
        self.assertEqual(merge_shards(required, [[two], [one]]), [one, two])
        cases = [[[one], []], [[one, two], [one]],
                 [[{**one, 'ids': ['b', 'a']}], [two]], [[{**one, 'probs': [float('nan'), .9]}], [two]],
                 [[{**one, 'probs': [1.1, .9]}], [two]]]
        for shards in cases:
            with self.assertRaises(ValueError):
                merge_shards(required, shards)

    def test_checkpoint_rejects_wrong_protocol_arm_and_changed_tensors(self) -> None:
        import torch
        head = build_native_residual_dag(2, 3, 0., .25)
        state = head.state_dict()
        cfg = {'epochs': 8, 'head': {'expected_params': sum(v.numel() for v in state.values())}}
        value = {'format': 'native_residual_dag_v1_experiment_only', 'config': cfg, 'epoch': 8,
                 'arm': 'residual_regularized', 'seed': 42, 'protocol_sha256': 'good',
                 'model_mode': {'fallback_mode': False}, 'model_state_dict': state}
        report = {'selection': 'fixed_final_epoch', 'identity_checks': {'val': {'passed': True}},
                  'final_state_sha256': state_sha(state)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'head.pt'
            torch.save(value, path)
            self.assertEqual(set(checked_checkpoint(path, cfg, 'good', report, 42)), set(state))
            for key, bad in [('protocol_sha256', 'wrong'), ('arm', 'residual'), ('epoch', 7)]:
                torch.save({**value, key: bad}, path)
                with self.assertRaises(ValueError):
                    checked_checkpoint(path, cfg, 'good', report, 42)
            bad_state = copy.deepcopy(value)
            bad_state['model_state_dict']['residual.weight'][0, 0] = float('nan')
            torch.save(bad_state, path)
            with self.assertRaises(ValueError):
                checked_checkpoint(path, cfg, 'good', report, 42)

    def test_query_workers_use_distinct_physical_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(data_dir=Path('data/CIRR'), output_dir=Path(tmp))
            calls = []
            with patch('benchmark_residual_qwen.run_streamed', side_effect=lambda c, l, r, e: calls.append((c, e)) or 0):
                launch(args, 'score', [0, 1])
            self.assertEqual({e['CUDA_VISIBLE_DEVICES'] for _, e in calls}, {'0', '1'})
            for command, env in calls:
                self.assertEqual(command[command.index('--shard') + 1], env['CUDA_VISIBLE_DEVICES'])

    def test_existing_scores_and_retrieval_cannot_be_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(output_dir=out, data_dir=Path('data/CIRR'), shard=0)
            (out / 'shard0.json').write_text('original')
            with patch('benchmark_residual_qwen.frozen') as check:
                with self.assertRaises(FileExistsError):
                    score_worker(args)
                check.assert_not_called()
            (out / 'selection.json').write_text('original')
            with patch('benchmark_residual_qwen.verify_source') as check:
                with self.assertRaises(FileExistsError):
                    retrieve(args, {}, {})
                check.assert_not_called()
            self.assertEqual((out / 'shard0.json').read_text(), 'original')

    def test_pinpoint_blocked_before_configuration_or_models(self) -> None:
        with patch.object(sys, 'argv', ['benchmark_residual_qwen', '--data-dir', 'data/pinpoint', '--output-dir', 'unused']), \
             patch('benchmark_residual_qwen.stage1.config') as cfg:
            with self.assertRaises(PinPointTrainingViolationError):
                main()
            cfg.assert_not_called()

    def test_all_three_heads_and_backbone_stay_below_budget_with_qwen(self) -> None:
        auditor = PipelineComplianceAuditor()
        auditor.register_component('backbone', 'BAAI/BGE-VL-large', 'MIT', 427616513)
        for seed in (42, 43, 44):
            auditor.register_component(f'head{seed}', 'Native-Residual-DAG-v1', 'MIT', 11019776)
        auditor.register_component('reranker', 'Qwen/Qwen3-VL-Reranker-2B', 'Apache-2.0', 2127532032)
        self.assertEqual(auditor.total_parameters, 2588207873)
        self.assertTrue(auditor.to_dict()['compliant'])


if __name__ == '__main__':
    unittest.main()
