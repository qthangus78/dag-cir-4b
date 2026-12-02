"""Computational Efficiency & Hardware Profiler (CS419 Slide 6 & Slide 8).

Records:
- Hardware specifications (OS, CPU, RAM, GPU name & VRAM)
- Peak RAM & Peak GPU VRAM during inference
- Average, Median, P95 query latency (ms/query) & Throughput (QPS)
- Offline Indexing Cost reported strictly separately from Query Latency
"""

from __future__ import annotations

import os
import platform
import time
import tracemalloc
from typing import Any

import numpy as np


class SystemProfiler:
    """Tracks memory footprint, hardware environment, and per-query latency."""

    def __init__(self) -> None:
        self.latencies_ms: list[float] = []
        self.reranked_counts: list[int] = []
        self._peak_rss_mb: float = 0.0
        self._peak_vram_mb: float = 0.0
        self._start_wall: float = 0.0
        self._total_wall_sec: float = 0.0

    @staticmethod
    def get_hardware_info() -> dict[str, Any]:
        info: dict[str, Any] = {
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "cpu_processor": platform.processor() or platform.machine(),
            "cpu_logical_cores": os.cpu_count() or 1,
            "gpu_available": False,
            "gpu_name": "None (CPU Mode)",
            "gpu_count": 0,
        }
        try:
            import torch

            if torch.cuda.is_available():
                info["gpu_available"] = True
                info["gpu_count"] = torch.cuda.device_count()
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["gpu_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        except ImportError:
            pass
        return info

    @staticmethod
    def _has_psutil() -> bool:
        try:
            import psutil  # type: ignore  # noqa: F401

            return True
        except ImportError:
            return False

    @staticmethod
    def _current_process_rss_mb() -> float:
        try:
            import psutil  # type: ignore

            return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        except ImportError:
            curr, peak = tracemalloc.get_traced_memory()
            return max(curr, peak) / (1024 * 1024)

    def start_session(self) -> None:
        self.latencies_ms.clear()
        self.reranked_counts.clear()
        # tracemalloc hooks every Python allocation and inflates the measured
        # latency, so it is only a last resort when psutil is unavailable.
        if not self._has_psutil() and not tracemalloc.is_tracing():
            tracemalloc.start()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        self._peak_rss_mb = self._current_process_rss_mb()
        self._start_wall = time.perf_counter()

    def record_query(self, latency_ms: float, reranked_count: int = 0) -> None:
        self.latencies_ms.append(float(latency_ms))
        self.reranked_counts.append(int(reranked_count))
        self._peak_rss_mb = max(self._peak_rss_mb, self._current_process_rss_mb())

    def end_session(self) -> dict[str, Any]:
        self._total_wall_sec = time.perf_counter() - self._start_wall
        self._peak_rss_mb = max(self._peak_rss_mb, self._current_process_rss_mb())
        try:
            import torch

            if torch.cuda.is_available():
                self._peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        except ImportError:
            pass
        return self.summary()

    def summary(self) -> dict[str, Any]:
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        if arr.size == 0:
            lat_stats = {
                "num_queries": 0,
                "avg_latency_ms": 0.0,
                "median_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "throughput_qps": 0.0,
                "avg_reranked_candidates": 0.0,
            }
        else:
            lat_stats = {
                "num_queries": int(arr.size),
                "avg_latency_ms": round(float(np.mean(arr)), 3),
                "median_latency_ms": round(float(np.median(arr)), 3),
                "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
                "throughput_qps": round(
                    float(arr.size / max(self._total_wall_sec, 1e-6)), 2
                ),
                "avg_reranked_candidates": round(
                    float(np.mean(self.reranked_counts)), 2
                ),
            }

        return {
            "hardware": self.get_hardware_info(),
            "online_query_efficiency": lat_stats,
            "memory_footprint": {
                "peak_cpu_rss_mb": round(self._peak_rss_mb, 2),
                "peak_gpu_vram_mb": round(self._peak_vram_mb, 2),
            },
        }
