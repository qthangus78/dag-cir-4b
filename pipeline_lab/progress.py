"""Live notebook progress and durable worker logs."""
from __future__ import annotations

from pathlib import Path
import subprocess
import time
from typing import Any


def cuda_memory() -> dict[str, float]:
    import torch
    if not torch.cuda.is_available():
        return {}
    free, _ = torch.cuda.mem_get_info()
    return {'allocated_gib': torch.cuda.memory_allocated() / 2**30,
            'reserved_gib': torch.cuda.memory_reserved() / 2**30,
            'free_gib': free / 2**30}


def show_progress(phase: str, completed: int, total: int, started: float,
                  unit: str, include_cuda: bool = True, **details: Any) -> dict[str, Any]:
    elapsed = time.perf_counter() - started
    rate = completed / max(elapsed, 1e-9)
    row = {'phase': phase, unit: f'{completed}/{total}',
           'percent': round(100 * completed / max(total, 1), 2),
           'elapsed_seconds': round(elapsed, 2), 'per_second': round(rate, 3),
           'eta_seconds': round((total - completed) / rate, 1) if rate else None,
           **details, **{key: round(value, 3) for key, value in (cuda_memory() if include_cuda else {}).items()}}
    print(f'[{phase}] ' + ' | '.join(f'{k}={v}' for k, v in row.items() if k != 'phase'), flush=True)
    return row


def run_streamed(command: list[str], log_path: Path, cwd: Path,
                 env: dict[str, str] | None = None) -> int:
    """Tee worker output live. Inherit the parent's process group for cancellation."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               cwd=cwd, env=env, text=True, encoding='utf-8', errors='replace', bufsize=1)
    try:
        with log_path.open('w', encoding='utf-8') as log:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
        return process.wait()
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        process.stdout.close()
