"""Identity, learnability, split protection and T4 DAG experiment contracts."""
from __future__ import annotations

from contextlib import redirect_stdout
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'kaggle'), str(ROOT / 'kaggle/shared')]

from build_next_notebooks import t4_notebook as notebook, t4_payload as payload
from native_residual_runtime import normalize_train_val
from run_native_residual_ablation import config, identity_check, launch_workers, load_cache, main, verify_protocol
from src.data.schemas import PinPointTrainingViolationError, RelevanceJudgment
from src.models.native_residual_dag import build_native_residual_dag, estimate_native_residual_params
from src.training.native_residual import compose, evaluate, feature_tensors, objective, training_targets


class TestNativeResidual(unittest.TestCase):
    def test_zero_init_is_bitwise_native_and_projector_can_learn(self) -> None:
        import torch
        import torch.nn.functional as F
        torch.manual_seed(42)
        model = build_native_residual_dag(4, 6, 0.0, 0.25)
        images, texts = torch.randn(3, 4), torch.randn(3, 4)
        raw = images + texts
        output = model(F.normalize(images, dim=-1).unsqueeze(1), F.normalize(texts, dim=-1), raw, torch.zeros(3))
        self.assertTrue(torch.equal(output, F.normalize(raw, dim=-1)))
        loss = (output @ torch.randn(4, 3)).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.residual.weight.grad).all())
        self.assertGreater(float(model.residual.weight.grad.norm()), 0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), estimate_native_residual_params(4, 6))
        with torch.no_grad():
            model.residual.weight.add_(0.1 * model.residual.weight.grad)
        after = model(F.normalize(images, dim=-1).unsqueeze(1), F.normalize(texts, dim=-1), raw, torch.zeros(3))
        self.assertFalse(torch.equal(after, output))

    def test_regularizer_has_hand_computed_value(self) -> None:
        import torch
        output = torch.tensor([[0., 1.]], requires_grad=True)
        native = torch.tensor([[1., 0.]])
        gallery = torch.eye(2)
        targets = torch.tensor([[0., 1.]])
        mask = torch.tensor([[True, False]])
        loss, retrieval, drift = objective(output, native, gallery, targets, mask, 1., 2.)
        self.assertEqual(float(drift.detach()), 1.)
        self.assertAlmostEqual(float(loss.detach() - retrieval.detach()), 2.)
        loss.backward()
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_training_mask_excludes_ambiguous_and_duplicate_aliases(self) -> None:
        metadata = {'image_ids': ['ref', 'pos', 'dup', 'soft', 'other'], 'query_ids': ['q'],
                    'queries': [{'query_id': 'q', 'reference_ids': ['ref'], 'positive_ids': ['pos']}]}
        partition = {'image_ids': metadata['image_ids'], 'query_ids': ['q'],
                     'image_sha256': {'ref': 'r', 'pos': 'p', 'dup': 'p', 'soft': 's', 'other': 'o'},
                     'soft_target_ids': {'q': ['soft']}}
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {'CS419_EVAL_REGISTRY': str(Path(tmp) / 'registry.json')}):
            targets, mask = training_targets(metadata, partition, 'cpu')
            self.assertEqual(targets.tolist(), [[0., 1., 0., 0., 0.]])
            self.assertEqual(mask.tolist(), [[True, False, True, True, False]])
            with self.assertRaises(ValueError):
                training_targets({**metadata, 'query_ids': ['wrong']}, partition, 'cpu')

    def test_cached_evaluation_excludes_reference_and_preserves_query_mapping(self) -> None:
        images = np.asarray([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        meta = {'image_ids': ['r', 'p', 'n'], 'query_ids': ['q'],
                'queries': [{'query_id': 'q', 'reference_ids': ['r'], 'positive_ids': ['p']}]}
        features = feature_tensors({'images': images, 'texts': np.asarray([[-1., 2.]], dtype=np.float32),
                                    'beta': np.zeros(1, dtype=np.float32)}, meta, 'cpu')
        model = build_native_residual_dag(2, 3, 0., 0.25)
        self.assertTrue(identity_check(model, features, 1, 1e-6)['passed'])
        with redirect_stdout(io.StringIO()):
            result = evaluate(model, features, meta, {'q': RelevanceJudgment('q', {'p'}, {'n'})}, 1, 'test')
        self.assertEqual(result['predictions'][0]['ranked_image_ids'][0], 'p')
        self.assertNotIn('r', result['predictions'][0]['ranked_image_ids'])
        self.assertEqual(result['metrics']['Recall@1'], 1.)
        self.assertEqual(result['mean_native_drift'], 0.)

    def test_pinpoint_entrypoint_fails_before_config_or_torch_loading(self) -> None:
        with patch.object(sys, 'argv', ['run_native_residual_ablation', '--data-dir', 'data/pinpoint', '--output-dir', 'unused']), \
             patch('run_native_residual_ablation.config') as cfg:
            with self.assertRaises(PinPointTrainingViolationError):
                main()
            cfg.assert_not_called()

    def test_frozen_cache_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'cache').mkdir()
            (root / 'cache/train_features.npz').write_bytes(b'changed')
            (root / 'cache/train_report.json').write_text(json.dumps({'feature_sha256': 'wrong'}))
            with self.assertRaisesRegex(ValueError, 'Changed or fallback'):
                load_cache(root, 'train', 'cpu')

    def test_cache_and_training_workers_route_to_distinct_gpus(self) -> None:
        args = SimpleNamespace(config=Path('cfg'), data_dir=Path('data'), output_dir=Path('out'), model_path=Path('model'))
        for phase, entries in [('cache', [('train', '0'), ('val', '1')]),
                               ('train', [('residual', '0'), ('residual_regularized', '1')])]:
            calls = []
            def streamed(cmd, log, cwd, env):
                calls.append((cmd, env, log))
                return 0
            with tempfile.TemporaryDirectory() as tmp, patch('run_native_residual_ablation.run_streamed', side_effect=streamed):
                args.output_dir = Path(tmp)
                launch_workers(args, phase, entries)
            self.assertEqual({row[1]['CUDA_VISIBLE_DEVICES'] for row in calls}, {'0', '1'})
            self.assertEqual(len({str(row[2]) for row in calls}), 2)
            for command, env, _ in calls:
                self.assertEqual(env['HF_HUB_OFFLINE'], '1')
                self.assertNotIn('--teacher-output', command)

    def test_nonfinite_head_is_rejected_before_identity_or_ranking(self) -> None:
        import torch
        class BrokenHead(torch.nn.Module):
            def forward(self, refs, text, raw, beta):
                return raw * float('nan')
        meta = {'image_ids': ['r', 'p'], 'query_ids': ['q'],
                'queries': [{'query_id': 'q', 'reference_ids': ['r'], 'positive_ids': ['p']}]}
        features = feature_tensors({'images': np.eye(2, dtype=np.float32),
                                    'texts': np.ones((1, 2), dtype=np.float32),
                                    'beta': np.zeros(1, dtype=np.float32)}, meta, 'cpu')
        with self.assertRaisesRegex(ValueError, 'Nonfinite initial'):
            identity_check(BrokenHead(), features, 1, 1e-6)
        with self.assertRaisesRegex(ValueError, 'Nonfinite validation'):
            evaluate(BrokenHead(), features, meta, {'q': RelevanceJudgment('q', {'p'}, set())}, 1, 'bad')

    def test_normalization_preserves_reserved_train_metadata_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'mirror'
            source.mkdir()
            train_map = b'{"tr": "./train/tr.png"}\n'
            train_cap = b'[{"pairid": "a"}]\n'
            (source / 'split.rc2.train.json').write_bytes(train_map)
            (source / 'cap.rc2.train.json').write_bytes(train_cap)
            (source / 'split.rc2.val.json').write_text('{"va":"./dev/va.png"}')
            (source / 'cap.rc2.val.json').write_text('[{"pairid":"b"}]')
            (source / 'tr.png').write_bytes(b'train-image')
            (source / 'va.png').write_bytes(b'val-image')
            reservation = root / 'reservation.json'
            reservation.write_text(json.dumps({'metadata_sha256': {
                'image_splits/split.rc2.train.json': hashlib.sha256(train_map).hexdigest(),
                'captions/cap.rc2.train.json': hashlib.sha256(train_cap).hexdigest()}}))
            with redirect_stdout(io.StringIO()):
                normalize_train_val(source, root / 'CIRR', reservation, {'train': (1, 1), 'val': (1, 1)})
            self.assertEqual((root / 'CIRR/captions/cap.rc2.train.json').read_bytes(), train_cap)
            self.assertEqual((root / 'CIRR/train/tr.png').read_bytes(), b'train-image')
            self.assertEqual((root / 'CIRR/dev/va.png').read_bytes(), b'val-image')
            (source / 'cap.rc2.train.json').write_bytes(b'[]')
            with self.assertRaises(ValueError):
                normalize_train_val(source, root / 'bad', reservation, {'train': (1, 1), 'val': (1, 1)})

    def test_new_notebook_is_current_self_contained_and_has_no_ensemble_job(self) -> None:
        value = notebook()
        path = ROOT / 'kaggle/t4x2_online/cirr_native_residual_dag.ipynb'
        self.assertEqual(value, json.loads(path.read_text(encoding='utf-8')))
        for cell in value['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<cell>', 'exec')
        run_code = ''.join(value['cells'][5]['source'])
        self.assertIn('residual_qwen_runtime.py', run_code)
        self.assertNotIn('ensemble_runtime.py', run_code)
        with tempfile.TemporaryDirectory() as tmp:
            namespace = {'Path': Path, 'RUN_WORK': Path(tmp), 'LOGS': Path(tmp),
                         'hashlib': hashlib, 'zipfile': zipfile}
            exec(''.join(value['cells'][3]['source']), namespace)
            self.assertEqual(namespace['SOURCE_SHA256'], hashlib.sha256(payload()).hexdigest())
            self.assertEqual((namespace['CODE'] / 'scripts/run_native_residual_ablation.py').read_bytes(),
                             (ROOT / 'scripts/run_native_residual_ablation.py').read_bytes())

    def test_fixed_protocol_parameter_budget_and_seeds(self) -> None:
        cfg = config(ROOT / 'configs/kaggle/native_residual_t4x2.yaml')
        self.assertEqual(cfg['seeds'], [42, 43, 44])
        self.assertEqual(cfg['epochs'], 8)
        self.assertEqual(cfg['backbone']['expected_params'] + cfg['head']['expected_params'], 438636289)
        self.assertEqual(cfg['arms'], {'residual': 0.0, 'residual_regularized': 1.0})
        self.assertEqual(cfg['backbone']['dtype'], 'float16')


if __name__ == '__main__':
    unittest.main()
