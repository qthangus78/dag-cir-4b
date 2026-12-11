"""Controlled budgets, offline/online bootstraps and multi-GPU routing, without models."""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from pipeline_lab.ensemble import run, validate_results
from pipeline_lab.run import audit_specs, select_queries
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle'))
sys.path.insert(0, str(ROOT / 'kaggle/shared'))
from build_ensemble_notebooks import source_archive
from build_next_notebooks import rtx_notebook
from ensemble_runtime import normalize_val


class TestEnsembleNotebooks(unittest.TestCase):
    def test_active_offline_notebook_compiles(self) -> None:
        path = ROOT / 'kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb'
        nb = rtx_notebook()
        self.assertEqual(nb, json.loads(path.read_text(encoding='utf-8')))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook-cell>', 'exec')
        self.assertIn('QUERY_LIMIT = 0', ''.join(nb['cells'][1]['source']))
        self.assertIn('verify_component(CODE', ''.join(nb['cells'][3]['source']))

    def test_embedded_payload_excludes_weights_data_and_credentials(self) -> None:
        with zipfile.ZipFile(io.BytesIO(source_archive())) as archive:
            names = archive.namelist()
        self.assertIn('kaggle/shared/ensemble_runtime.py', names)
        self.assertIn('configs/kaggle/ensemble_t4x2.yaml', names)
        self.assertTrue(all(not n.endswith(('.safetensors', '.pt', '.ipynb', '.env')) for n in names))
        self.assertTrue(all(not n.startswith(('data/', 'outputs/', 'checkpoints/')) for n in names))

    def test_configs_use_same_method_but_device_appropriate_dtype_and_batches(self) -> None:
        configs = [yaml.safe_load((ROOT / 'configs/kaggle' / name).read_text())
                   for name in ('ensemble_rtx6000.yaml', 'ensemble_t4x2.yaml')]
        for cfg in configs:
            self.assertEqual(audit_specs(cfg, ['bge']).total_parameters, 2555148545)
            self.assertEqual(audit_specs(cfg, ['bge', 'clipstral']).total_parameters, 3796768770)
            for entry in audit_specs(cfg, ['bge']).entries:
                self.assertEqual(entry.dtype, cfg['dtype'])
        for key in ('seed', 'pool_size', 'text_weight', 'rrf_constant', 'fusion_alpha', 'pipelines'):
            self.assertEqual(configs[0][key], configs[1][key])
        self.assertEqual(configs[1]['dtype'], 'float16')
        self.assertEqual(configs[0]['query_limit'], 0)
        self.assertEqual(len(configs[1]['profiles']['ensemble']['gpu_memory_gib']), 2)

    def test_results_reject_partial_nonfinite_duplicate_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'selection.json').write_text(json.dumps({'query_ids': ['q']}))
            (out / 'suite.yaml').write_text('pool_size: 2\ndtype: float16\n')
            original = {'pipeline': 'bge', 'query_ids': ['q'],
                        'predictions': [{'query_id': 'q', 'ranked_image_ids': ['b', 'a']}],
                        'rerank_scores': [{'query_id': 'q', 'ids': ['a', 'b'], 'probs': [0.2, 0.9]}],
                        'model_mode': {'fallback_mode': False, 'valid_for_submission': False},
                        'audit': {'compliant': True, 'total_parameters': 2555148545,
                                  'components': [{'counted_mode': 'exact_pytorch'}]},
                        'metrics': {}, 'stage1_metrics': {}}
            path = out / 'bge.result.json'
            path.write_text(json.dumps(original))
            self.assertTrue(validate_results(out, ['bge'])['complete'])
            cases = []
            bad = copy.deepcopy(original)
            bad['predictions'] = []
            cases.append(bad)
            bad = copy.deepcopy(original)
            bad['rerank_scores'][0]['probs'][0] = float('nan')
            cases.append(bad)
            bad = copy.deepcopy(original)
            bad['predictions'][0]['ranked_image_ids'] = ['a', 'a']
            cases.append(bad)
            bad = copy.deepcopy(original)
            bad['model_mode']['fallback_mode'] = True
            cases.append(bad)
            bad = copy.deepcopy(original)
            bad['audit']['total_parameters'] = 4_000_000_001
            cases.append(bad)
            for bad in cases:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    validate_results(out, ['bge'])

    def test_two_gpu_workers_receive_distinct_devices_and_unique_logs(self) -> None:
        for devices in (['0'], ['0', '1']):
            with tempfile.TemporaryDirectory() as tmp:
                out, logs = Path(tmp) / 'out', Path(tmp) / 'logs'
                out.mkdir()
                calls = []
                def streamed(command, log, cwd, env):
                    calls.append((command, log, env['CUDA_VISIBLE_DEVICES']))
                    return 0
                with patch('pipeline_lab.ensemble.run_streamed', side_effect=streamed), \
                     patch('pipeline_lab.ensemble.verify_source'), \
                     patch('pipeline_lab.ensemble.validate_results', return_value={'complete': True}):
                    run(Path('config'), Path('data'), out, logs, devices)
                self.assertEqual(calls[0][2], '0')
                workers = {c[0][c[0].index('--name') + 1]: c for c in calls if '--worker' in c[0]}
                self.assertEqual(workers['bge'][2], '0')
                self.assertEqual(workers['bge_clipstral'][2], devices[-1])
                self.assertNotEqual(workers['bge'][1], workers['bge_clipstral'][1])

    def test_failure_is_not_reported_as_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            out.mkdir()
            def streamed(command, log, cwd, env):
                return int('--name' in command and command[command.index('--name') + 1] == 'bge_clipstral')
            with patch('pipeline_lab.ensemble.run_streamed', side_effect=streamed):
                with self.assertRaises(RuntimeError):
                    run(Path('config'), Path('data'), out, Path(tmp) / 'logs', ['0', '1'])
            self.assertFalse(json.loads((out / 'comparison.json').read_text())['complete'])

    def test_mirror_rejects_wrong_split_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'split.rc2.val.json').write_text('{}')
            (root / 'cap.rc2.val.json').write_text('[]')
            with self.assertRaises(ValueError):
                normalize_val(root, root / 'normalized')
            self.assertFalse((root / 'normalized').exists())

    def test_changed_dataset_is_rejected_before_neural_workers(self) -> None:
        from pipeline_lab.run import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = yaml.safe_load((ROOT / 'configs/kaggle/ensemble_t4x2.yaml').read_text())
            cfg.update(expected_queries=2, expected_images=2)
            config = root / 'config.yaml'
            config.write_text(yaml.safe_dump(cfg))
            ds = SimpleNamespace(queries=[SimpleNamespace(query_id='a'), SimpleNamespace(query_id='b')],
                                 corpus=[None, None])
            argv = ['run.py', '--config', str(config), '--output-dir', str(root / 'results'),
                    '--pipelines', 'bge', 'bge_clipstral']
            with patch.object(sys, 'argv', argv), patch('pipeline_lab.run.load_data', return_value=ds), \
                 patch('pipeline_lab.run.dataset_hash', return_value='wrong'), \
                 patch('pipeline_lab.run.run_streamed') as worker:
                with self.assertRaisesRegex(ValueError, 'differs from the frozen baseline'):
                    main()
                worker.assert_not_called()
            self.assertFalse((root / 'results').exists())

    def test_live_stream_gpu_environment_is_passed_to_child(self) -> None:
        from pipeline_lab.progress import run_streamed
        import os
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'console.log'
            code = run_streamed([sys.executable, '-c', 'import os; print(os.environ["CUDA_VISIBLE_DEVICES"])'],
                                path, ROOT, dict(os.environ, CUDA_VISIBLE_DEVICES='1'))
            self.assertEqual(code, 0)
            self.assertEqual(path.read_text().strip(), '1')


if __name__ == '__main__':
    unittest.main()
