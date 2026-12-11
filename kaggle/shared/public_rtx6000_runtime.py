"""Fully offline public BGE100+Qwen BF16 inference and checked submission export."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'kaggle')]

from offline_assets import file_hash, locate_component, read_manifest, verify_component
from pipeline_lab.progress import run_streamed
from retrieval_notebook_runtime import install_retrieval_overlay
from teacher_notebook_runtime import preflight


def restore_public_inputs(root: Path, work: Path, origin: dict[str, Any]) -> Path:
    """Decode original ZIP bytes into writable storage, without repacking the CSVs."""
    if (origin.get('public_inputs_member') != 'public_inputs.b64'
            or origin.get('public_inputs_encoding') != 'base64'):
        raise ValueError('Attach the updated public code Dataset with base64-protected public inputs')
    blob = base64.b64decode((root / 'public_inputs.b64').read_bytes(), validate=True)
    if hashlib.sha256(blob).hexdigest() != origin['public_inputs_sha256']:
        raise ValueError('Decoded public CSV archive checksum mismatch')
    path = work / 'public_inputs.zip'
    if path.exists() and path.read_bytes() != blob:
        raise FileExistsError('Preserve previous public inputs; use a new run directory')
    path.write_bytes(blob)
    print('[public-input] restored original ZIP bytes from base64; SHA256 PASS', flush=True)
    return path


def offline_config(catalog: Path, settings: Path, runtime: Path) -> dict[str, Any]:
    import yaml
    from run_public_pretrained import profile_config
    cfg = profile_config(catalog, 'bge100')
    options = yaml.safe_load(settings.read_text(encoding='utf-8'))
    cfg.update({k: options[k] for k in ('dtype', 'run_mode', 'score_devices', 'image_batch_size', 'profiles')})
    cfg['models']['bge']['image_batch_size'] = options['image_batch_size']
    cfg['reranker']['batch_size'] = options['reranker_batch_size']
    cfg['reranker']['batch_policy'] = options['reranker_batch_policy']
    for spec, key in ((cfg['models']['bge'], 'bge'), (cfg['reranker'], 'reranker')):
        spec.update(runtime_root=str(runtime), runtime_key=key, runtime_kind='cirr-runtime')
    return cfg


def execute(work: Path, logs: Path) -> None:
    origin = json.loads((ROOT / 'public_origin.json').read_text(encoding='utf-8'))
    if origin.get('run_mode') != 'submission' or origin.get('git_dirty') is not False or not origin.get('git_commit'):
        raise RuntimeError('Public submission needs a clean committed snapshot; regenerate after review/commit')
    for name, sha in origin['source_sha256'].items():
        if file_hash(ROOT / name) != sha:
            raise ValueError('Public source differs from frozen origin')
    public_zip = restore_public_inputs(ROOT, work, origin)
    # Force HF offline; all package/model resolution below uses local Input components.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    inputs = Path('/kaggle/input')
    runtime = locate_component(inputs, work, 'cirr-runtime')
    verify_component(runtime, 'cirr-runtime')
    component = locate_component(inputs, work, 'cirr-dataset')
    manifest = read_manifest(component, 'cirr-dataset')
    if manifest.get('contains_pinpoint') is not False:
        raise ValueError('Expected the existing CIRR-only Dataset')
    def child(command: list[str], env: dict[str, str], directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if run_streamed(command, directory / 'console.log', ROOT, env):
            raise RuntimeError(f'Offline public phase failed: {directory}; keep partial logs')
    env = install_retrieval_overlay(ROOT, inputs, work, logs, runtime, runner=child)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO', CUDA_VISIBLE_DEVICES='0')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '8'
    env['PYTHONPATH'] = str(ROOT / 'kaggle/shared') + os.pathsep + str(ROOT / 'scripts') + os.pathsep + env['PYTHONPATH']
    config = work / 'public_config.yaml'
    child([sys.executable, '-u', '-c',
           'from pathlib import Path; import yaml; from public_rtx6000_runtime import offline_config; '
           f'root=Path({str(ROOT)!r}); cfg=offline_config(root/"configs/kaggle/public_t4x2.yaml",'
           f'root/"configs/kaggle/public_bge100_rtx6000.yaml",Path({str(runtime)!r})); '
           f'Path({str(config)!r}).write_text(yaml.safe_dump(cfg))'], env, logs / 'config')
    preflight(ROOT, 'public_rtx', env, logs, str(config), runner=child)
    phase, receipt = work / 'public_phase', work / 'public_phase_receipt.json'
    child([sys.executable, '-u', '-c',
           'import json; from pathlib import Path; from pipeline_lab.public_phase import prepare_phase; '
           f'r=prepare_phase(Path({str(public_zip)!r}),Path({str(component / "CIRR")!r}),'
           f'json.loads(Path({str(component / "component_manifest.json")!r}).read_text(encoding="utf-8-sig")),'
           f'Path({str(phase)!r}),4181,2297); Path({str(receipt)!r}).write_text(json.dumps(r))'], env, logs / 'public_inputs')
    child([sys.executable, '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    child([sys.executable, '-B', '-u', str(ROOT / 'scripts/run_public_pretrained.py'), '--config', str(config),
           '--data-dir', str(phase), '--phase-receipt', str(receipt), '--cirr-root', str(component / 'CIRR'),
           '--origin', str(ROOT / 'public_origin.json'), '--output-dir', str(work / 'results')], env, logs / 'experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    args = parser.parse_args()
    execute(args.work, args.logs)
