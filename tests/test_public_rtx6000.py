"""Offline public RTX config, one-device query coverage and submission source guards."""
from __future__ import annotations

import io
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'kaggle'), str(ROOT / 'kaggle/shared')]

from build_public_rtx6000_notebook import notebook, package_source, source_payload
from public_rtx6000_runtime import execute, offline_config, restore_public_inputs
from run_public_pretrained import score_devices, shard_positions
from pipeline_lab.batching import probe_items


class TestPublicRtx6000(unittest.TestCase):
    def test_code_input_includes_offline_retrieval_installer_and_runtime(self) -> None:
        with patch('build_public_rtx6000_notebook.payload', return_value=(b'payload', {})) as build:
            source_payload(Path('public.zip'))
            extras = {p.relative_to(ROOT).as_posix() for p in build.call_args.args[2]}
            self.assertTrue({'kaggle/retrieval_notebook_runtime.py', 'kaggle/shared/public_rtx6000_runtime.py',
                             'configs/kaggle/public_bge100_rtx6000.yaml'} <= extras)
            self.assertTrue(build.call_args.kwargs['encode_public_inputs'])

    def test_public_inputs_restore_exact_zip_bytes_and_detect_corruption(self) -> None:
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as stream:
            stream.writestr('queries.csv', 'input_id,instruction\nq,change\n')
            stream.writestr('images.csv', 'image_id,location\ni,dev/i.png\n')
        blob = raw.getvalue()
        origin = {'public_inputs_member': 'public_inputs.b64', 'public_inputs_encoding': 'base64',
                  'public_inputs_sha256': hashlib.sha256(blob).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'input'; root.mkdir()
            work = Path(tmp) / 'work'; work.mkdir()
            (root / 'public_inputs.b64').write_bytes(base64.b64encode(blob))
            path = restore_public_inputs(root, work, origin)
            self.assertEqual(path.read_bytes(), blob)
            self.assertFalse((root / 'public_inputs.zip').exists())
            (root / 'public_inputs.b64').write_bytes(base64.b64encode(b'corrupt'))
            with self.assertRaises(ValueError):
                restore_public_inputs(root, work, origin)
            self.assertEqual(path.read_bytes(), blob)
            (root / 'public_inputs.b64').write_bytes(base64.b64encode(blob))
            path.write_bytes(b'previous-run')
            with self.assertRaises(FileExistsError):
                restore_public_inputs(root, work, origin)

    def test_representative_calibration_covers_range_without_changing_inference_inputs(self) -> None:
        items = list(range(10))
        self.assertEqual(probe_items(items, 4, True), [0, 3, 6, 9])
        self.assertEqual(probe_items(items, 4, False), [0, 1, 2, 3])
        self.assertEqual(probe_items(items, 10, True), items)
        self.assertEqual(items, list(range(10)))
        with self.assertRaises(ValueError):
            probe_items(items, 11, True)

    def test_config_keeps_method_but_uses_measured_bf16_and_96gb_policy(self) -> None:
        cfg = offline_config(ROOT / 'configs/kaggle/public_t4x2.yaml',
                             ROOT / 'configs/kaggle/public_bge100_rtx6000.yaml', Path('/runtime'))
        self.assertEqual(set(cfg['candidate_arms']), {'bge100'})
        self.assertEqual(set(cfg['models']), {'bge'})
        self.assertEqual(cfg['dtype'], 'bfloat16')
        self.assertEqual(cfg['run_mode'], 'submission')
        self.assertEqual(cfg['query_limit'], 0)
        self.assertEqual(cfg['output_k'], 50)
        self.assertEqual(cfg['fusion_alpha'], .68)
        self.assertEqual(score_devices(cfg), ['0'])
        self.assertEqual(cfg['reranker']['batch_policy']['candidates'], [128, 256, 512, 768, 1024])
        self.assertEqual(cfg['reranker']['batch_policy']['target_allocated_gib'], 86)
        self.assertEqual(cfg['reranker']['batch_policy']['min_free_gib'], 6)
        for spec in (cfg['models']['bge'], cfg['reranker']):
            self.assertEqual(spec['runtime_root'], str(Path('/runtime')))
        self.assertEqual(cfg['models']['bge']['parameters'] + cfg['reranker']['parameters'], 2555148545)

    def test_one_gpu_gets_every_query_and_t4_shards_remain_disjoint(self) -> None:
        self.assertEqual(shard_positions(4181, 0, 1), list(range(4181)))
        left, right = shard_positions(4181, 0, 2), shard_positions(4181, 1, 2)
        self.assertEqual(set(left) & set(right), set())
        self.assertEqual(sorted(left + right), list(range(4181)))
        self.assertEqual(score_devices({}), ['0', '1'])
        with self.assertRaises(ValueError):
            shard_positions(4181, 1, 1)
        with self.assertRaises(ValueError):
            score_devices({'score_devices': ['0', '0']})

    def test_dirty_source_stops_offline_runtime_before_assets_or_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch('public_rtx6000_runtime.ROOT', Path(tmp)), \
             patch('public_rtx6000_runtime.locate_component') as locate:
            (Path(tmp) / 'public_origin.json').write_text(json.dumps({'run_mode': 'submission', 'git_dirty': True}))
            with self.assertRaises(RuntimeError):
                execute(Path(tmp), Path(tmp) / 'logs')
            locate.assert_not_called()

    def test_notebook_compiles_offline_and_only_links_checked_zip(self) -> None:
        value = notebook({'git_commit': 'abc', 'git_dirty': True, 'run_mode': 'submission'})
        self.assertIn('PREVIEW', ''.join(value['cells'][0]['source']))
        for item in value['cells']:
            if item['cell_type'] == 'code':
                compile(''.join(item['source']), '<public-rtx-cell>', 'exec')
        self.assertIn('public_rtx6000_runtime.py', ''.join(value['cells'][5]['source']))
        self.assertIn('results/submissions', ''.join(value['cells'][7]['source']))
        self.assertNotIn('snapshot_download', ''.join(value['cells'][3]['source']))

    def test_package_blocks_dirty_source_and_is_mount_discoverable(self) -> None:
        from offline_assets import locate_component, verify_component
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, 'w') as stream:
            stream.writestr('public_origin.json', '{"git_dirty":false}')
            stream.writestr('public_inputs.b64', base64.b64encode(b'public-csv-placeholder'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mount = root / 'input/code'
            mount.mkdir(parents=True)
            target = mount / 'cirr_code.zip'
            with self.assertRaises(RuntimeError):
                package_source(blob.getvalue(), {'git_dirty': True}, target)
            self.assertFalse(target.exists())
            package_source(blob.getvalue(), {'git_dirty': False, 'git_commit': 'abc'}, target)
            with zipfile.ZipFile(target) as packaged:
                self.assertIn('public_inputs.b64', packaged.namelist())
                self.assertFalse(any(name.endswith('.zip') for name in packaged.namelist()))
            component = locate_component(root / 'input', root / 'work', 'cirr-code')
            self.assertEqual(verify_component(component, 'cirr-code')['kind'], 'cirr-code')
            with self.assertRaises(FileExistsError):
                package_source(blob.getvalue(), {'git_dirty': False, 'git_commit': 'abc'}, target)


if __name__ == '__main__':
    unittest.main()
