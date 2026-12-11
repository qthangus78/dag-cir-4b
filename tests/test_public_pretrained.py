"""Public-only inputs, independent parameter budgets, label-free ranking and ZIP guards."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'kaggle'), str(ROOT / 'kaggle/shared')]

from build_public_notebooks import notebook
from pipeline_lab.public_phase import checked_experiment, checked_export, fuse, phase_tables, prepare_phase, sha, validate_origin
from run_public_pretrained import local_metrics, merge_scores, profile_config
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.models.param_auditor import PipelineComplianceAuditor


def public_bytes() -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        z.writestr('images.csv', 'image_id,location\ncirr:img:r,dev/r.png\ncirr:img:p,dev/p.png\n')
        z.writestr('queries.csv', 'input_id,instruction,reference_image_id,reference_image_id_2\n'
                   'cirr:val:q:1,change it,cirr:img:r,\n')
    return stream.getvalue()


class TestPublicPretrained(unittest.TestCase):
    def test_bge100_profile_runs_one_method_and_no_other_backbone(self) -> None:
        cfg = profile_config(ROOT / 'configs/kaggle/public_t4x2.yaml', 'bge100')
        self.assertEqual(set(cfg['models']), {'bge'})
        self.assertEqual(set(cfg['candidate_arms']), {'bge100'})
        self.assertEqual(cfg['candidate_arms']['bge100']['per_model_k'], 100)
        self.assertEqual(cfg['candidate_arms']['bge100']['max_candidates'], 100)
        self.assertEqual(cfg['stage1_exports'], [])
        self.assertEqual(cfg['output_k'], 50)
        self.assertEqual(cfg['fusion_alpha'], .68)
        self.assertEqual(cfg['dtype'], 'float16')
        self.assertEqual(cfg['query_limit'], 0)
        self.assertEqual(cfg['expected_queries'], 4181)
        self.assertEqual(cfg['expected_images'], 2297)
        self.assertEqual(cfg['models']['bge']['parameters'] + cfg['reranker']['parameters'], 2555148545)

    def test_bge100_experiment_notebook_uses_correct_profile_and_outputs(self) -> None:
        value = notebook('bge100', b'code archive', {'git_dirty': True, 'run_mode': 'experiment'})
        for item in value['cells']:
            if item['cell_type'] == 'code':
                compile(''.join(item['source']), '<bge100-public-cell>', 'exec')
        run = ''.join(value['cells'][5]['source'])
        self.assertIn("'--experiment', 'bge100'", run)
        self.assertIn('QUERY_LIMIT = 0', ''.join(value['cells'][1]['source']))
        download = ''.join(value['cells'][7]['source'])
        self.assertIn('results/methods', download)
        self.assertNotIn('results/submissions', download)
        submission = notebook('bge100', b'code archive', {'git_dirty': True, 'run_mode': 'submission'})
        self.assertIn('PREVIEW', ''.join(submission['cells'][0]['source']))
        self.assertIn('results/submissions', ''.join(submission['cells'][7]['source']))

    def test_profiles_each_under_4b_and_never_load_three_backbones(self) -> None:
        expected = {'bge': 2555148545, 'clipstral': 3796768770, 'siglip2': 3691704243}
        for name, total in expected.items():
            cfg = profile_config(ROOT / 'configs/kaggle/public_t4x2.yaml', name)
            self.assertEqual(sum(s['parameters'] for s in cfg['models'].values()) + cfg['reranker']['parameters'], total)
            self.assertLessEqual(total, 4000000000)
            self.assertLessEqual(len(cfg['models']), 2)
            self.assertEqual(cfg['query_limit'], 0)
            self.assertNotIn('training_config', cfg)
            self.assertEqual(cfg['run_mode'], 'experiment')

    def test_public_csv_verbatim_ids_and_no_train_archive_extraction(self) -> None:
        queries, images = phase_tables(public_bytes(), 1, 2)
        self.assertEqual(queries[0]['input_id'], 'cirr:val:q:1')
        self.assertEqual(images[0]['image_id'], 'cirr:img:r')
        with self.assertRaises(ValueError):
            phase_tables(public_bytes(), 2, 2)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            z.writestr('../queries.csv', 'malicious')
        with self.assertRaises(ValueError):
            phase_tables(stream.getvalue(), 1, 2)

    def test_prepare_keeps_empty_labels_checks_image_hash_and_does_not_load_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'CIRR/dev').mkdir(parents=True)
            files = {}
            for name in ('r', 'p'):
                image = root / f'CIRR/dev/{name}.png'
                image.write_bytes(name.encode())
                files[f'CIRR/dev/{name}.png'] = {'bytes': 1, 'sha256': sha(name.encode())}
            public = root / 'public.zip'
            public.write_bytes(public_bytes())
            report = prepare_phase(public, root / 'CIRR', {'files': files}, root / 'phase', 1, 2)
            self.assertEqual(report['query_ids'], ['cirr:val:q:1'])
            self.assertFalse(report['public_labels_used_for_ranking'])
            q = json.loads((root / 'phase/queries.json').read_text())[0]
            self.assertEqual(q['positive_ids'], [])
            self.assertEqual(q['modification_text'], 'change it')
            loaded = CIRRDataset(root / 'phase', split='val', for_training=False)
            self.assertEqual([Path(c.image_path) for c in loaded.corpus],
                             [root / f'CIRR/dev/{n}.png' for n in ('r', 'p')])
            self.assertEqual(loaded.queries[0].reference_paths, [str(root / 'CIRR/dev/r.png')])
            (root / 'CIRR/dev/p.png').write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                prepare_phase(public, root / 'CIRR', {'files': files}, root / 'changed', 1, 2)

    def test_unified_loader_keeps_posix_absolute_mount_paths_on_any_host(self) -> None:
        mounted = '/kaggle/input/datasets/owner/cirr-dataset/CIRR/dev/r.png'
        class MountedPath(PurePosixPath):
            def resolve(self):
                return self
            def exists(self):
                return str(self) == mounted
        ds = object.__new__(CIRRDataset)
        ds.root_dir = MountedPath('/tmp/public_phase')
        with patch('src.data.cirr_dataset.Path', MountedPath):
            self.assertEqual(ds._resolve_image_path(mounted), mounted)

    def test_local_metrics_require_frozen_label_metadata_after_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cirr = root / 'CIRR'
            files = {}
            contents = {'captions/cap.rc2.val.json': json.dumps([
                {'pairid': 1, 'reference': 'r', 'target_hard': 'p', 'caption': 'change it',
                 'img_set': {'members': ['r', 'p']}}]).encode(),
                'image_splits/split.rc2.val.json': b'{"r":"dev/r.png","p":"dev/p.png"}',
                'dev/r.png': b'r', 'dev/p.png': b'p'}
            for name, blob in contents.items():
                path = cirr / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
                files['CIRR/' + name] = {'bytes': len(blob), 'sha256': sha(blob)}
            public = root / 'public.zip'
            public.write_bytes(public_bytes())
            receipt = prepare_phase(public, cirr, {'files': files}, root / 'phase', 1, 2)
            predictions = [QueryPrediction('cirr:val:q:1', ['cirr:img:p'])]
            result = local_metrics(cirr, root / 'phase', predictions, receipt['local_eval_metadata'])
            self.assertEqual(result['metrics']['mAP@1'], 1.)
            (cirr / 'captions/cap.rc2.val.json').write_text('[]')
            with self.assertRaises(ValueError):
                local_metrics(cirr, root / 'phase', predictions, receipt['local_eval_metadata'])

    def test_fusion_uses_each_arm_prior_and_shared_probs_without_labels(self) -> None:
        raw = [{'query_id': 'q', 'ids': ['a', 'b', 'c'], 'probs': [.2, .9, .1]}]
        rows = [{'query_id': 'q', 'ids': ['a', 'b'], 'scores': [1., 0.]}]
        self.assertEqual(fuse(rows, raw, 0., 2)[0].ranked_image_ids, ['a', 'b'])
        self.assertEqual(fuse(rows, raw, .68, 2)[0].ranked_image_ids, ['b', 'a'])
        with self.assertRaises(ValueError):
            fuse(rows, [{**raw[0], 'probs': [.2, float('nan'), .1]}], .68, 2)

    def test_gpu_merge_rejects_duplicate_or_partial_coverage(self) -> None:
        rows = [{'query_id': 'q', 'ids': ['a']}]
        shard = {'rows': [{'query_id': 'q', 'ids': ['a'], 'probs': [.5]}]}
        self.assertEqual(merge_scores(rows, [shard])[0]['probs'], [.5])
        for shards in ([shard, shard], [], [{'rows': [{'query_id': 'q', 'ids': ['a'], 'probs': [2.]}]}]):
            with self.assertRaises(ValueError):
                merge_scores(rows, shards)

    def test_checked_export_orders_phase_csv_and_rejects_dirty_partial_reference_and_budget(self) -> None:
        qids = ['q1', 'q2']
        ids = [f'i{i}' for i in range(51)]
        phase = {'query_ids': qids, 'gallery_ids': ids, 'references': {q: ['i50'] for q in qids}}
        auditor = PipelineComplianceAuditor()
        module = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 10)])
        auditor.register_component('backbone', 'test', 'MIT', 10, module, 'float16')
        audit = auditor.to_dict()
        origin = {'git_commit': 'committed', 'git_dirty': False}
        predictions = [QueryPrediction(q, ids[:50]) for q in reversed(qids)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = checked_export(predictions, phase, audit, origin, out / 'good')
            self.assertTrue(result['model_mode']['valid_for_submission'])
            with zipfile.ZipFile(result['paths']['zip']) as z:
                self.assertEqual(z.namelist(), ['submission.csv'])
                rows = list(csv.DictReader(io.StringIO(z.read('submission.csv').decode())))
                self.assertEqual([r['input_id'] for r in rows], qids)
            with self.assertRaises(ValueError):
                checked_export(predictions, phase, audit, {**origin, 'git_dirty': True}, out / 'dirty')
            with self.assertRaises(ValueError):
                checked_export(predictions[:1], phase, audit, origin, out / 'subset')
            wrong = [QueryPrediction(q, ids[1:]) for q in qids]
            with self.assertRaises(ValueError):
                checked_export(wrong, phase, audit, origin, out / 'ref')
            fake_audit = {**audit, 'components': [{**audit['components'][0], 'parameters': 4000000001}]}
            with self.assertRaises(RuntimeError):
                checked_export(predictions, phase, fake_audit, origin, out / 'overbudget')
            with self.assertRaises(FileExistsError):
                checked_export(predictions, phase, audit, origin, out / 'good')

    def test_experiment_allows_dirty_snapshot_but_submission_stays_strict(self) -> None:
        dirty = {'git_commit': 'base', 'git_dirty': True}
        validate_origin(dirty, 'experiment')
        validate_origin({'git_commit': None, 'git_dirty': True}, 'experiment')
        with self.assertRaises(ValueError):
            validate_origin(dirty, 'submission')
        with self.assertRaises(ValueError):
            validate_origin(dirty, 'unknown')

    def test_experiment_results_keep_false_flag_and_create_no_submission_zip(self) -> None:
        ids = [f'i{i}' for i in range(51)]
        phase = {'query_ids': ['q'], 'gallery_ids': ids, 'references': {'q': ['i50']}}
        auditor = PipelineComplianceAuditor()
        module = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 10)])
        auditor.register_component('backbone', 'test', 'MIT', 10, module, 'float16')
        predictions = [QueryPrediction('q', ids[:50])]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'experiment'
            result = checked_experiment(predictions, phase, auditor.to_dict(), {'git_dirty': True}, out)
            self.assertFalse(result['model_mode']['valid_for_submission'])
            self.assertNotIn('zip', result['paths'])
            self.assertEqual(list(out.glob('*.zip')), [])
            self.assertTrue((out / 'results.json').is_file())
            with self.assertRaises(FileExistsError):
                checked_experiment(predictions, phase, auditor.to_dict(), {'git_dirty': True}, out)
            with self.assertRaises(ValueError):
                checked_experiment([QueryPrediction('q', ids[1:])], phase, auditor.to_dict(), {}, Path(tmp) / 'bad')

    def test_dirty_submission_runtime_stops_before_network(self) -> None:
        from public_pretrained_runtime import execute
        with tempfile.TemporaryDirectory() as tmp, \
             patch('public_pretrained_runtime.ROOT', Path(tmp)), \
             patch('teacher_notebook_runtime.install_overlay') as install:
            (Path(tmp) / 'public_origin.json').write_text(json.dumps({
                'git_dirty': True, 'git_commit': 'base', 'run_mode': 'submission'}))
            with self.assertRaises(RuntimeError):
                execute(Path(tmp), Path(tmp) / 'logs', 'bge')
            install.assert_not_called()

    def test_notebooks_compile_and_default_to_experiment_without_commit_gate(self) -> None:
        for name in ('bge', 'clipstral', 'siglip2'):
            value = notebook(name, b'code archive', {'git_dirty': True})
            for c in value['cells']:
                if c['cell_type'] == 'code':
                    compile(''.join(c['source']), '<public-cell>', 'exec')
            self.assertIn('EXPERIMENT', ''.join(value['cells'][0]['source']))
            run = ''.join(value['cells'][5]['source'])
            self.assertIn('public_pretrained_runtime.py', run)
            self.assertNotIn('residual', run)
            preview = notebook(name, b'code archive', {'git_dirty': True, 'run_mode': 'submission'})
            self.assertIn('PREVIEW', ''.join(preview['cells'][0]['source']))


if __name__ == '__main__':
    unittest.main()
