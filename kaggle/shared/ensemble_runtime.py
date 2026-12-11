"""Prepare offline/online ensemble experiments without running neural inference here."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle')]

from offline_assets import locate_component, read_manifest, verify_component
from pipeline_lab.progress import run_streamed
from teacher_notebook_runtime import install_overlay, preflight
from retrieval_notebook_runtime import install_retrieval_overlay


def run_child(command: list[str], env: dict[str, str], logs: Path) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    if (code := run_streamed(command, logs / 'console.log', ROOT, env)):
        raise subprocess.CalledProcessError(code, command)


def normalize_val(source: Path, target: Path) -> Path:
    """Normalize the public CIRR mirror without changing IDs, captions or qrels."""
    from PIL import Image
    mappings = list(source.rglob('split.rc2.val.json'))
    captions = list(source.rglob('cap.rc2.val.json'))
    if len(mappings) != 1 or len(captions) != 1:
        raise ValueError('Expected exactly one official CIRR val mapping/caption pair')
    mapping = json.loads(mappings[0].read_text(encoding='utf-8'))
    annotations = json.loads(captions[0].read_text(encoding='utf-8'))
    if len(mapping) != 2297 or len(annotations) != 4181:
        raise ValueError('CIRR mirror must contain 2297 val images and 4181 queries')
    # Only select val files; never download or interpret PinPoint data.
    by_name: dict[str, list[Path]] = {}
    for path in source.rglob('*'):
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            by_name.setdefault(path.name, []).append(path)
    normalized = {}
    from pipeline_lab.progress import show_progress
    import time
    started = time.perf_counter()
    for index, (image_id, relative) in enumerate(mapping.items(), 1):
        candidates = by_name.get(Path(relative).name, [])
        if len(candidates) != 1:
            raise ValueError(f'Missing or ambiguous CIRR val image: {image_id}')
        path = candidates[0]
        with Image.open(path) as image:
            image.verify()
        dest = target / 'dev' / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                os.link(path, dest)
            except OSError:
                shutil.copyfile(path, dest)
        normalized[image_id] = 'dev/' + path.name
        if index % 250 == 0 or index == len(mapping):
            show_progress('data-prepare', index, len(mapping), started, 'unique_val_images', include_cuda=False)
    for folder in ('captions', 'image_splits'):
        (target / folder).mkdir(parents=True, exist_ok=True)
    (target / 'captions/cap.rc2.val.json').write_text(json.dumps(annotations), encoding='utf-8')
    (target / 'image_splits/split.rc2.val.json').write_text(json.dumps(normalized), encoding='utf-8')
    return target


def prepare_online(code: Path, work: Path, logs: Path) -> tuple[dict[str, str], Path]:
    """Use dedicated child overlays; preserve the Kaggle CUDA torch installation."""
    env = install_overlay(code, Path('/kaggle/input'), work, False, logs, runner=run_child)
    target = work / 'ensemble_packages'
    run_child([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                   '--no-deps', '--only-binary=:all:', '--target', str(target), '--upgrade',
                   '-r', str(code / 'kaggle/retrieval-extra-requirements.txt'),
                   '-r', str(code / 'kaggle/shared/ensemble-extra-requirements.txt')], env, logs / 'extras_install')
    env['PYTHONPATH'] = str(target) + os.pathsep + env['PYTHONPATH']
    # Keep the data download's dependency resolution separate from inference packages.
    download_packages = work / 'download_packages'
    download_env = dict(os.environ, PYTHONPATH=str(download_packages), PYTHONUNBUFFERED='1')
    run_child([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                   '--target', str(download_packages), 'kagglehub==0.3.13'], download_env, logs / 'download_install')
    location = logs / 'data_download.json'
    script = ('import json, kagglehub; from pathlib import Path; '
              'p=kagglehub.dataset_download("anhngzv/cirr-cir"); '
              f'Path({str(location)!r}).write_text(json.dumps({{"source":"anhngzv/cirr-cir","path":p}}))')
    run_child([sys.executable, '-u', '-c', script], download_env, logs / 'data_download')
    return env, Path(json.loads(location.read_text())['path'])


def execute(mode: str, work: Path, logs: Path, query_limit: int | None = None,
            experiment: str = 'top50') -> None:
    import yaml
    logs.mkdir(parents=True, exist_ok=True)
    print(f'[disk] free={shutil.disk_usage(work).free / 2**30:.1f} GiB; temp assets stay outside results ZIP', flush=True)
    if experiment not in {'top50', 'candidate-pools', 'bge-depth'} or (mode != 'offline' and experiment != 'top50'):
        raise ValueError('Candidate pool pilot requires the offline RTX6000 workflow')
    config_name = ('bge_depth_rtx6000.yaml' if experiment == 'bge-depth' else
                  'candidate_pools_rtx6000.yaml' if experiment == 'candidate-pools' else
                   ('ensemble_rtx6000.yaml' if mode == 'offline' else 'ensemble_t4x2.yaml'))
    cfg: dict[str, Any] = yaml.safe_load((ROOT / 'configs/kaggle' / config_name).read_text(encoding='utf-8'))
    if query_limit is not None:
        if query_limit < 0 or (mode == 'offline' and experiment in {'top50', 'bge-depth'} and query_limit != 0):
            raise ValueError('Offline notebook requires full val; online limit must be nonnegative')
        cfg['query_limit'] = query_limit
    if mode == 'offline':
        inputs = Path('/kaggle/input')
        runtime = locate_component(inputs, work, 'cirr-runtime')
        verify_component(runtime, 'cirr-runtime')
        data_component = locate_component(inputs, work, 'cirr-dataset')
        read_manifest(data_component, 'cirr-dataset')
        data = data_component / 'CIRR'
        env = install_retrieval_overlay(ROOT, inputs, work, logs, runtime, runner=run_child)
        resolved = [(cfg['models']['bge'], runtime, 'bge', 'cirr-runtime'),
                    (cfg['reranker'], runtime, 'reranker', 'cirr-runtime')]
        if 'clipstral' in cfg['models']:
            extra = locate_component(inputs, work, 'cirr-ensemble-extra')
            verify_component(extra, 'cirr-ensemble-extra')
            target = work / 'ensemble_packages'
            tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
            run_child([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                           '--only-binary=:all:', '--find-links', str(extra / 'wheels' / tag),
                           '--target', str(target), '--upgrade',
                           '-r', str(ROOT / 'kaggle/shared/ensemble-extra-requirements.txt')], env, logs / 'extras_install')
            env['PYTHONPATH'] = str(target) + os.pathsep + env['PYTHONPATH']
            resolved.append((cfg['models']['clipstral'], extra, 'clipstral', 'cirr-ensemble-extra'))
        for spec, root, key, kind in resolved:
            spec.update(runtime_root=str(root), runtime_key=key, runtime_kind=kind)
        devices = ['0']
    else:
        env, mirror = prepare_online(ROOT, work, logs)
        # Normalize in the overlay process so the same pinned Pillow is used.
        data = work / 'CIRR'
        run_child([sys.executable, '-u', '-c',
            'from pathlib import Path; from ensemble_runtime import normalize_val; '
            f'normalize_val(Path({str(mirror)!r}), Path({str(data)!r}))'],
            dict(env, PYTHONPATH=str(ROOT / 'kaggle/shared') + os.pathsep + env['PYTHONPATH']), logs / 'data_prepare')
        devices = ['0', '1']
        # Resolve all pinned snapshots before concurrent workers; no competing downloads.
        specs = [*cfg['models'].values(), cfg['reranker']]
        run_child([sys.executable, '-u', '-c',
            'from huggingface_hub import snapshot_download; '
            f'specs={specs!r}; '
            '[(print("[download]", s["id"], s["revision"], flush=True), '
            'snapshot_download(s["id"], revision=s["revision"])) for s in specs]'], env, logs / 'model_download')
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '8' if mode == 'offline' else '2'
    # Actual encoder/query and reranker forwards happen in the retrieve/rerank workers.
    frozen_config = work / 'experiment.yaml'
    frozen_config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    preflight(ROOT, 'ensemble', env, logs, str(frozen_config), runner=run_child)
    run_child([sys.executable, '-u', '-c',
                   ('import cv2; ' if 'clipstral' in cfg['models'] else '') +
                   'import qwen_vl_utils, av, requests; '
                   'from transformers import AutoModel, Qwen3VLForConditionalGeneration; '
                   'print("Ensemble dependency imports PASS")'], env, logs / 'imports')
    run_child([sys.executable, '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    entrypoint = 'scripts/benchmark_candidate_pools.py' if experiment != 'top50' else 'pipeline_lab/ensemble.py'
    command = [sys.executable, '-u', str(ROOT / entrypoint), '--config', str(frozen_config),
               '--data-dir', str(data), '--output-dir', str(work / 'results')]
    if experiment == 'top50':
        command += ['--logs', str(logs / 'workers'), '--devices', *devices]
    run_child(command, env, logs / 'experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['offline', 'online'], required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--query-limit', type=int)
    parser.add_argument('--experiment', choices=['top50', 'candidate-pools', 'bge-depth'], default='top50')
    args = parser.parse_args()
    execute(args.mode, args.work, args.logs, args.query_limit, args.experiment)
