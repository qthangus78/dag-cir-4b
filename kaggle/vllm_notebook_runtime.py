"""Isolated online vLLM pilot environment; no HTTP inference or kernel mutation."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

from offline_assets import file_hash
from process_monitor import run_monitored


def install_vllm_environment(code: Path, work: Path, logs: Path) -> tuple[Path, dict[str, str]]:
    if sys.platform != 'linux':
        raise RuntimeError('The pinned vLLM pilot requires Linux CUDA (Kaggle), not Windows')
    lock = code / 'kaggle/vllm-requirements.txt'
    destination = Path(tempfile.gettempdir()) / 'cirr_vllm_env' / file_hash(lock)[:16]
    python = destination / 'bin/python'
    env = dict(os.environ)
    # Prevent the offline teacher overlay or user package paths from leaking in.
    for name in ('PYTHONPATH', 'PYTHONHOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        env.pop(name, None)
    env.update(PYTHONIOENCODING='utf-8', TOKENIZERS_PARALLELISM='false', USE_HUB_KERNELS='NO',
               VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[name] = '8'
    if not python.exists():
        # Full isolation avoids pre-existing Kaggle package conflicts and kernel mutation.
        run_monitored([sys.executable, '-m', 'venv', str(destination)], env, logs / 'venv')
    marker = destination / '.installation_complete'
    if not marker.exists():
        if shutil.disk_usage(destination).free < 18 * 2**30:
            raise OSError('Need at least 18 GiB free temp disk for isolated vLLM/CUDA dependencies')
        run_monitored([str(python), '-m', 'pip', 'install', '--no-cache-dir', '--disable-pip-version-check',
            '--report', str(logs / 'pip_install_report.json'), '-r', str(lock)], env, logs / 'install_vllm')
        run_monitored([str(python), '-m', 'pip', 'check'], env, logs / 'pip_check')
        marker.write_text(file_hash(lock), encoding='ascii')
    run_monitored([str(python), '-m', 'pip', 'freeze'], env, logs / 'pip_freeze')
    # Internet is needed for package installation only; inference resolves local snapshots.
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=os.pathsep.join([str(code), str(code / 'kaggle')]))
    for name in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'COHERE_API_KEY', 'GOOGLE_API_KEY',
                 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(name, None)
    run_monitored([str(python), '-c',
        'import torch,vllm,qwen_vl_utils,transformers; '
        'from vllm import LLM; '
        'assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); '
        'assert hasattr(LLM,"classify") and hasattr(LLM,"apply_model"); '
        'assert torch.__version__.split("+")[0] == "2.11.0"; '
        'assert vllm.__version__ == "0.23.0"; '
        'print("vLLM import/CUDA preflight PASS",torch.__version__,vllm.__version__,transformers.__version__)'],
        env, logs / 'preflight_vllm')
    return python, env
