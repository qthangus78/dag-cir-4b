"""Offline full-validation contracts without loading model weights."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from pipeline_lab.assets import resolve_snapshot
from pipeline_lab.run import audit_specs, main


class TestFullValNotebook(unittest.TestCase):
    def test_notebook_code_compiles_and_only_runs_full_bge(self) -> None:
        sys.path.insert(0, str(Path('kaggle').resolve()))
        from build_full_val_notebook import notebook as generated_notebook
        notebook = generated_notebook()
        sources = []
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                ast.parse(source)
                sources.append(source)
        combined = '\n'.join(sources)
        self.assertIn("'--queries', '0', '--pipelines', 'bge'", combined)
        self.assertIn("'cirr-runtime'", combined)
        self.assertIn('finally:', combined)
        self.assertIn('install_retrieval_overlay', combined)
        self.assertNotIn('LIMIT_QUERIES', combined)
        self.assertNotIn('find_model(', combined)

    def test_config_is_full_val_and_budget_under_cap(self) -> None:
        cfg = yaml.safe_load(Path('configs/bge_qwen_full_val_lab.yaml').read_text())
        self.assertTrue(cfg['require_full_val'])
        self.assertEqual((cfg['expected_queries'], cfg['expected_images']), (4181, 2297))
        self.assertEqual(cfg['query_limit'], 0)
        self.assertEqual(cfg['pool_size'], 50)
        self.assertEqual(audit_specs(cfg, ['bge']).total_parameters, 2555148545)

    def test_subset_and_smoke_rejected_before_output(self) -> None:
        dataset = SimpleNamespace(queries=[None] * 4181, corpus=[None] * 2297)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'run'
            for extra in (['--queries', '2'], ['--smoke']):
                argv = ['run.py', '--config', 'configs/bge_qwen_full_val_lab.yaml',
                        '--output-dir', str(out), '--pipelines', 'bge', *extra]
                with patch.object(sys, 'argv', argv), patch('pipeline_lab.run.load_data', return_value=dataset):
                    with self.assertRaises(SystemExit):
                        main()
                self.assertFalse(out.exists())

    def test_runtime_revision_and_hash_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'models/bge'
            model.mkdir(parents=True)
            (model / 'model.safetensors').write_bytes(b'test checksum payload')
            spec = {'id': 'BAAI/BGE-VL-large', 'revision': 'pinned',
                    'runtime_root': str(root), 'runtime_key': 'bge'}
            manifest = {'format_version': 2, 'kind': 'cirr-runtime', 'models': {'bge': {
                'repo': spec['id'], 'revision': 'pinned', 'files': {
                    'model.safetensors': hashlib.sha256(b'test checksum payload').hexdigest()}}}}
            (root / 'component_manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(Path(resolve_snapshot(spec)), model)
            wrong = copy.deepcopy(spec)
            wrong['revision'] = 'wrong'
            with self.assertRaises(ValueError):
                resolve_snapshot(wrong)
            (model / 'model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                resolve_snapshot(spec)

    def test_retrieval_extras_present_in_runtime_linux_wheels(self) -> None:
        # Validate the exact offline pins without requiring multi-GB runtime assets in CI.
        from packaging.requirements import Requirement
        pins = [Requirement(line) for line in Path('kaggle/retrieval-extra-requirements.txt').read_text().splitlines()
                if line and not line.startswith('#')]
        self.assertIn('qwen-vl-utils', [p.name for p in pins])
        self.assertTrue(all(str(p.specifier).startswith('==') for p in pins))

    def test_bootstrap_installs_missing_dependency_before_gpu_job(self) -> None:
        from unittest.mock import Mock
        kaggle_path = str(Path('kaggle').resolve())
        with patch.object(sys, 'path', [kaggle_path, *sys.path]):
            import retrieval_notebook_runtime as runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'kaggle').mkdir()
            (root / 'kaggle/retrieval-extra-requirements.txt').write_text('qwen-vl-utils==0.0.14\n')
            calls = []
            with patch.object(runtime, 'install_overlay', return_value={'PYTHONPATH': 'base'}), \
                 patch.object(runtime, 'run_monitored', side_effect=lambda args, env, log: calls.append(args)):
                # pip normally creates its target; emulate that in the fake runner.
                original = runtime.run_monitored.side_effect
                def run(args, env, log):
                    original(args, env, log)
                    if '--target' in args:
                        Path(args[args.index('--target')+1]).mkdir(parents=True)
                runtime.run_monitored.side_effect = run
                env = runtime.install_retrieval_overlay(root, root, root / 'work', root / 'logs', root / 'runtime')
            self.assertIn('--no-index', calls[0])
            self.assertIn(str(root / 'runtime/wheels' / f'cp{sys.version_info.major}{sys.version_info.minor}'), calls[0])
            self.assertIn('import qwen_vl_utils, av, requests', calls[1][2])
            self.assertTrue(env['PYTHONPATH'].endswith('base'))
