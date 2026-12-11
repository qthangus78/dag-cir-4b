"""Online-only T4 bootstrap for the native-residual training experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle')]

from offline_assets import file_hash
from pipeline_lab.progress import run_streamed
from teacher_notebook_runtime import install_overlay, preflight


def run_child(command: list[str], env: dict[str, str], output: Path) -> None:
    """Tee within the outer notebook process group, so cancellation reaches every worker."""
    output.mkdir(parents=True, exist_ok=True)
    code = run_streamed(command, output / 'console.log', ROOT, env)
    if code:
        raise subprocess.CalledProcessError(code, command)


def normalize_train_val(source: Path, target: Path, reservation: Path,
                        expected_counts: dict[str, tuple[int, int]]) -> Path:
    """Retain original metadata bytes required by the frozen training reservation."""
    from pipeline_lab.progress import show_progress
    manifest = json.loads(reservation.read_text(encoding='utf-8'))
    selected: dict[str, tuple[Path, Path, dict[str, str]]] = {}
    for split, (images, queries) in expected_counts.items():
        mappings = list(source.rglob(f'split.rc2.{split}.json'))
        captions = list(source.rglob(f'cap.rc2.{split}.json'))
        if len(mappings) != 1 or len(captions) != 1:
            raise ValueError(f'Expected one official CIRR {split} metadata pair')
        mapping = json.loads(mappings[0].read_text(encoding='utf-8'))
        if len(mapping) != images or len(json.loads(captions[0].read_text(encoding='utf-8'))) != queries:
            raise ValueError(f'Unexpected CIRR {split} inventory')
        selected[split] = (mappings[0], captions[0], mapping)
    for relative, expected in manifest['metadata_sha256'].items():
        path = selected['train'][0 if relative.startswith('image_splits/') else 1]
        if file_hash(path) != expected:
            raise ValueError('Public mirror train metadata differs from frozen audit reservation')
    by_name: dict[str, list[Path]] = {}
    for path in source.rglob('*'):
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            by_name.setdefault(path.name, []).append(path)
    for split, (mapping_file, caption_file, mapping) in selected.items():
        started = time.perf_counter()
        for done, (iid, relative) in enumerate(mapping.items(), 1):
            candidates = by_name.get(Path(relative).name, [])
            if len(candidates) != 1:
                raise ValueError(f'Missing/ambiguous CIRR image: {iid}')
            dest = (target / relative).resolve()
            dest.relative_to(target.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise FileExistsError('Use a fresh normalized dataset directory')
            try:
                os.link(candidates[0], dest)
            except OSError:
                shutil.copyfile(candidates[0], dest)
            if done % 1000 == 0 or done == len(mapping):
                show_progress(f'prepare-{split}', done, len(mapping), started, 'unique_images', include_cuda=False)
        for folder, path in (('image_splits', mapping_file), ('captions', caption_file)):
            (target / folder).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / folder / path.name)
    return target


def execute(work: Path, logs: Path) -> None:
    # Config is only read after installing the pinned YAML dependency in a child overlay.
    env = install_overlay(ROOT, Path('/kaggle/input'), work, False, logs, runner=run_child)
    config_path = ROOT / 'configs/kaggle/native_residual_t4x2.yaml'
    preflight(ROOT, 'native_residual', env, logs, str(config_path), runner=run_child)
    download_packages = work / 'download_packages'
    download_env = dict(os.environ, PYTHONPATH=str(download_packages), PYTHONUNBUFFERED='1')
    run_child([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                   '--target', str(download_packages), 'kagglehub==0.3.13'], download_env, logs / 'download_install')
    location = logs / 'data_download.json'
    run_child([sys.executable, '-u', '-c',
        'import json, kagglehub; from pathlib import Path; '
        'p=kagglehub.dataset_download("anhngzv/cirr-cir"); '
        f'Path({str(location)!r}).write_text(json.dumps({{"source":"anhngzv/cirr-cir","path":p}}))'],
        download_env, logs / 'data_download')
    source = Path(json.loads(location.read_text())['path'])
    data = work / 'CIRR'
    env['PYTHONPATH'] = str(ROOT / 'kaggle/shared') + os.pathsep + env['PYTHONPATH']
    run_child([sys.executable, '-u', '-c',
        'from pathlib import Path; import yaml; from native_residual_runtime import normalize_train_val; '
        f'cfg=yaml.safe_load(Path({str(config_path)!r}).read_text()); '
        f'normalize_train_val(Path({str(source)!r}), Path({str(data)!r}), '
        f'Path({str(ROOT)!r}) / cfg["audit_manifest"], '
        '{s:(cfg["expected_"+s+"_images"],cfg["expected_"+s+"_queries"]) for s in ("train","val")})'],
        env, logs / 'data_prepare')
    snapshot = logs / 'model_download.json'
    run_child([sys.executable, '-u', '-c',
        'import json, yaml; from pathlib import Path; from huggingface_hub import snapshot_download; '
        f'cfg=yaml.safe_load(Path({str(config_path)!r}).read_text())["backbone"]; '
        'print("[download]", cfg["backbone_name"], cfg["revision"], flush=True); '
        'p=snapshot_download(cfg["backbone_name"], revision=cfg["revision"]); '
        f'Path({str(snapshot)!r}).write_text(json.dumps({{"path":p,"model":cfg["backbone_name"],"revision":cfg["revision"]}}))'],
        env, logs / 'model_download')
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_DISABLE_TELEMETRY='1')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '2'
    run_child([sys.executable, '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    run_child([sys.executable, '-B', '-u', str(ROOT / 'scripts/run_native_residual_ablation.py'),
                   '--config', str(config_path), '--data-dir', str(data),
                   '--model-path', json.loads(snapshot.read_text())['path'],
                   '--output-dir', str(work / 'results')], env, logs / 'experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    args = parser.parse_args()
    execute(args.work, args.logs)
