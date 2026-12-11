"""Install retrieval extras from the existing runtime; verify imports before GPU work."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable
import sys

from offline_assets import file_hash
from process_monitor import run_monitored
from teacher_notebook_runtime import install_overlay


def install_retrieval_overlay(code: Path, inputs: Path, work: Path, logs: Path,
                              runtime: Path, runner: Callable[..., None] | None = None) -> dict[str, str]:
    env = install_overlay(code, inputs, work, True, logs, runner=runner)
    lock = code / 'kaggle/retrieval-extra-requirements.txt'
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    destination = work / 'retrieval_packages' / tag / file_hash(lock)[:16]
    marker = destination / '.installation_complete'
    if not marker.exists():
        (runner or run_monitored)([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                       '--no-index', '--no-deps', '--only-binary=:all:', '--upgrade',
                       '--find-links', str(runtime / 'wheels' / tag), '--target', str(destination),
                       '-r', str(lock)], env, logs / 'retrieval_install')
        marker.write_text(file_hash(lock), encoding='ascii')
    env['PYTHONPATH'] = str(destination) + os.pathsep + env['PYTHONPATH']
    # Avoid oversubscribing small matrix products on many-core Kaggle hosts.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '8'
    (runner or run_monitored)([sys.executable, '-c',
                   'import qwen_vl_utils, av, requests; from qwen_vl_utils import process_vision_info; '
                   'from transformers import Qwen3VLForConditionalGeneration; '
                   'print("Retrieval dependencies PASS", qwen_vl_utils.__file__)'],
                  env, logs / 'retrieval_dependencies')
    return env
