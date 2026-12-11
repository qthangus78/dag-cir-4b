"""Label-blind throughput calibration and ordered CUDA OOM recovery."""
from __future__ import annotations

import gc
import time
from typing import Any, Callable

from scripts.teacher_batching import adaptive_batches


def choose_probe(probes: list[dict[str, Any]], target: float, minimum_free: float) -> int:
    valid = [p for p in probes if not p['oom'] and p['allocated_gib'] <= target
             and p['free_gib'] >= minimum_free]
    if not valid:
        raise RuntimeError('No calibration batch meets memory policy; inspect batch_calibration.json')
    return max(valid, key=lambda p: (p['pairs_per_second'], -p['batch_size']))['batch_size']


def cleanup_cuda() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def probe_items(items: list[Any], size: int, evenly: bool) -> list[Any]:
    """Choose label-free representative inputs; measured inference order stays intact."""
    if not 1 <= size <= len(items):
        raise ValueError('Invalid calibration sample size')
    if not evenly or size == 1:
        return items[:size]
    return [items[i * (len(items) - 1) // (size - 1)] for i in range(size)]


def calibrate(items: list[Any], policy: dict[str, Any], score: Callable,
              record: Callable) -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Adaptive throughput calibration requires CUDA')
    probes = []
    started_all = time.perf_counter()
    for size in policy['candidates']:
        if size > len(items):
            continue
        cleanup_cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f'[calibration] START batch={size}; processed_probe_pairs={sum(p["batch_size"] for p in probes) if probes else 0}', flush=True)
        started = time.perf_counter()
        failed = False
        try:
            outputs = score(probe_items(items, size, policy.get('sample_evenly', False)))
            if len(outputs) != size:
                raise ValueError('Calibration output count mismatch')
            del outputs
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            failed = True
        seconds = time.perf_counter() - started
        free, _ = torch.cuda.mem_get_info()
        probe = {'batch_size': size, 'seconds': seconds, 'oom': failed,
                 'sampling': 'evenly_spaced_pairs' if policy.get('sample_evenly', False) else 'prefix',
                 'allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                 'reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                 'free_gib': free / 2**30, 'pairs_per_second': size / max(seconds, 1e-9)}
        probes.append(probe)
        cleanup_cuda()
        record({'probes': probes, 'complete': False})
        print('[batch probe]', probe, flush=True)
        if failed:
            break
    result = {'probes': probes, 'complete': True,
              'selected_batch': choose_probe(probes, policy['target_allocated_gib'], policy['min_free_gib']),
              'calibration_seconds': time.perf_counter() - started_all,
              'selection': 'highest measured pairs/s within memory limits; no labels or output quality used'}
    record(result)
    print(f'[calibration] SELECTED batch={result["selected_batch"]}; reason={result["selection"]}', flush=True)
    return result


def scored_batches(items: list[Any], size: int, score: Callable,
                   failures: list[dict[str, Any]]) -> Any:
    import torch
    def cleanup() -> None:
        print(f'[OOM] batch={failures[-1]["batch_size"]}; splitting without changing inputs/model', flush=True)
        cleanup_cuda()
    return adaptive_batches(items, size, score, torch.cuda.OutOfMemoryError, cleanup, failures)
