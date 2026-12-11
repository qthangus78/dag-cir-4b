"""T4x2 public inference bootstrap: mounted CIRR images and embedded public CSVs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'kaggle')]

from offline_assets import file_hash, locate_component, read_manifest
from process_monitor import run_monitored


def execute(work: Path, logs: Path, name: str) -> None:
    # Experimental inference keeps source hashes without requiring a Git commit.
    origin = json.loads((ROOT / 'public_origin.json').read_text(encoding='utf-8'))
    run_mode = origin.get('run_mode', 'experiment')
    if run_mode not in {'experiment', 'submission'}:
        raise ValueError('Unknown public inference mode')
    if run_mode == 'submission' and (origin.get('git_dirty') is not False or not origin.get('git_commit')):
        raise RuntimeError('Submission mode requires a clean committed snapshot; experiment mode does not')
    for relative, expected in origin['source_sha256'].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError('Embedded public source differs from its provenance')
    if file_hash(ROOT / 'public_inputs.zip') != origin['public_inputs_sha256']:
        raise ValueError('Embedded public CSV archive changed')
    component = locate_component(Path('/kaggle/input'), work, 'cirr-dataset')
    manifest = read_manifest(component, 'cirr-dataset')
    if manifest.get('contains_pinpoint') is not False:
        raise ValueError('Attach the existing CIRR-only Dataset')
    cirr = component / 'CIRR'
    def child(command: list[str], env: dict[str, str], directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        # The outer notebook monitor owns the group; descendants tee without new groups.
        from pipeline_lab.progress import run_streamed
        if run_streamed(command, directory / 'console.log', ROOT, env):
            raise RuntimeError(f'Public phase failed: {directory}')
    from teacher_notebook_runtime import install_overlay, preflight
    env = install_overlay(ROOT, Path('/kaggle/input'), work, False, logs, runner=child)
    target = work / 'public_packages'
    requirements = [str(ROOT / 'kaggle/retrieval-extra-requirements.txt')]
    if name == 'clipstral':
        requirements.append(str(ROOT / 'kaggle/shared/ensemble-extra-requirements.txt'))
    command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps',
               '--only-binary=:all:', '--target', str(target), '--upgrade']
    for requirement in requirements:
        command += ['-r', requirement]
    child(command, env, logs / 'retrieval_install')
    env['PYTHONPATH'] = str(ROOT / 'scripts') + os.pathsep + str(target) + os.pathsep + env['PYTHONPATH']
    config = work / 'public_config.yaml'
    child([sys.executable, '-u', '-c',
           'from pathlib import Path; import yaml; from run_public_pretrained import profile_config; '
           f'cfg=profile_config(Path({str(ROOT / "configs/kaggle/public_t4x2.yaml")!r}),{name!r}); cfg["run_mode"]={run_mode!r}; '
           f'Path({str(config)!r}).write_text(yaml.safe_dump(cfg))'], env, logs / 'config')
    preflight(ROOT, 'public_t4', env, logs, str(config), runner=child)
    child([sys.executable, '-u', '-c',
           'import qwen_vl_utils,av,requests; from transformers import AutoModel,Qwen3VLForConditionalGeneration; '
           + ('import cv2; ' if name == 'clipstral' else '') + 'print("Public HF dependencies PASS",flush=True)'],
          env, logs / 'imports')
    phase = work / 'public_phase'
    receipt = work / 'public_phase_receipt.json'
    child([sys.executable, '-u', '-c',
           'import json; from pathlib import Path; from pipeline_lab.public_phase import prepare_phase; '
           f'r=prepare_phase(Path({str(ROOT / "public_inputs.zip")!r}),Path({str(cirr)!r}),'
           f'json.loads(Path({str(component / "component_manifest.json")!r}).read_text(encoding="utf-8-sig")), '
           f'Path({str(phase)!r}),4181,2297); '
           f'Path({str(receipt)!r}).write_text(json.dumps(r))'], env, logs / 'public_inputs')
    child([sys.executable, '-u', '-c',
           'import yaml; from pathlib import Path; from huggingface_hub import snapshot_download; '
           f'cfg=yaml.safe_load(Path({str(config)!r}).read_text()); '
           '[(print("[download]",s["id"],s["revision"],flush=True),'
           'snapshot_download(s["id"],revision=s["revision"])) for s in [*cfg["models"].values(),cfg["reranker"]]]'],
          env, logs / 'model_download')
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO', HF_HUB_DISABLE_TELEMETRY='1')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '2'
    child([sys.executable, '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    child([sys.executable, '-B', '-u', str(ROOT / 'scripts/run_public_pretrained.py'), '--config', str(config),
           '--data-dir', str(phase), '--phase-receipt', str(receipt), '--cirr-root', str(cirr),
           '--origin', str(ROOT / 'public_origin.json'), '--output-dir', str(work / 'results')], env, logs / 'experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--experiment', choices=['bge100', 'bge', 'clipstral', 'siglip2'], required=True)
    args = parser.parse_args()
    execute(args.work, args.logs, args.experiment)
