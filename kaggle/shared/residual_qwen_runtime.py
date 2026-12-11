"""Online bootstrap for the controlled residual-head plus Qwen HF experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle'), str(ROOT / 'kaggle/shared')]

from native_residual_runtime import run_child
from offline_assets import file_hash, locate_component, read_manifest
from src.data.schemas import DatasetSplitGuard
from teacher_notebook_runtime import install_overlay, preflight


def prepare_input_data(inputs: Path, work: Path, logs: Path) -> Path:
    """Reuse the user's mounted CIRR component; never fall back to a mirror download."""
    component = locate_component(inputs, work, 'cirr-dataset')
    manifest = read_manifest(component, 'cirr-dataset')
    data = component / 'CIRR'
    DatasetSplitGuard.assert_trainable('CIRR mounted training dataset', data)
    if manifest.get('contains_pinpoint') is not False:
        raise ValueError('Expected the existing CIRR-only Dataset component')
    for split in ('train', 'val'):
        expected_purpose = 'training' if split == 'train' else 'evaluation_only'
        if manifest['splits'][split]['purpose'] != expected_purpose:
            raise ValueError('Wrong CIRR train/val split declaration')
        for name in (f'image_splits/split.rc2.{split}.json', f'captions/cap.rc2.{split}.json'):
            relative = 'CIRR/' + name
            path = data / name
            expected = manifest['files'][relative]
            if path.stat().st_size != expected['bytes'] or file_hash(path) != expected['sha256']:
                raise ValueError(f'CIRR Input metadata checksum mismatch: {relative}')
    logs.mkdir(parents=True, exist_ok=True)
    (logs / 'data_source.json').write_text(json.dumps({
        'source': 'attached_cirr_dataset', 'component': str(component), 'path': str(data),
        'component_manifest_sha256': file_hash(component / 'component_manifest.json'),
        'mirror_downloaded': False,
        'verification': 'metadata hashes here; frozen train partition/val image hashes before neural workers',
    }, indent=2), encoding='utf-8')
    print(f'[data] Using your attached cirr-dataset: {data}; no CIRR download', flush=True)
    return data


def execute(work: Path, logs: Path, query_limit: int) -> None:
    if query_limit < 0:
        raise ValueError('Query limit must be nonnegative; 0 means full val')
    # Resolve Input first, so a missing/wrong Dataset stops before installs or downloads.
    data = prepare_input_data(Path('/kaggle/input'), work, logs)
    env = install_overlay(ROOT, Path('/kaggle/input'), work, False, logs, runner=run_child)
    target = work / 'retrieval_packages'
    run_child([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps',
               '--only-binary=:all:', '--target', str(target), '--upgrade',
               '-r', str(ROOT / 'kaggle/retrieval-extra-requirements.txt')], env, logs / 'retrieval_install')
    env['PYTHONPATH'] = str(ROOT / 'kaggle/shared') + os.pathsep + str(target) + os.pathsep + env['PYTHONPATH']
    config = ROOT / 'configs/kaggle/residual_qwen_t4x2.yaml'
    preflight(ROOT, 'residual_qwen', env, logs, str(config), runner=run_child)
    run_child([sys.executable, '-u', '-c',
               'import qwen_vl_utils, av, requests; from qwen_vl_utils import process_vision_info; '
               'from transformers import Qwen3VLForConditionalGeneration; print("HF dependencies PASS", flush=True)'],
              env, logs / 'retrieval_dependencies')
    snapshots = logs / 'model_download.json'
    run_child([sys.executable, '-u', '-c',
               'import json,yaml; from pathlib import Path; from huggingface_hub import snapshot_download; '
               f'root=Path({str(ROOT)!r}); cfg=yaml.safe_load(Path({str(config)!r}).read_text()); '
               'b=yaml.safe_load((root/cfg["training_config"]).read_text())["backbone"]; '
               'print("[download] pinned BGE and Qwen HF; no Clipstral/teacher",flush=True); '
               'paths={"bge":snapshot_download(b["backbone_name"],revision=b["revision"]),'
               '"reranker":snapshot_download(cfg["reranker"]["id"],revision=cfg["reranker"]["revision"])}; '
               f'Path({str(snapshots)!r}).write_text(json.dumps(paths))'], env, logs / 'model_download')
    model_paths = json.loads(snapshots.read_text())
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_DISABLE_TELEMETRY='1')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '2'
    run_child([sys.executable, '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    run_child([sys.executable, '-B', '-u', str(ROOT / 'scripts/benchmark_residual_qwen.py'),
               '--config', str(config), '--data-dir', str(data), '--model-path', model_paths['bge'],
               '--reranker-path', model_paths['reranker'], '--query-limit', str(query_limit),
               '--output-dir', str(work / 'results')], env, logs / 'experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--query-limit', type=int, default=128)
    args = parser.parse_args()
    execute(args.work, args.logs, args.query_limit)
