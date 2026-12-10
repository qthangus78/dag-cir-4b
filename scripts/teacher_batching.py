"""Batch decoding and hardware-only OOM recovery for offline teachers."""
from __future__ import annotations
from collections import deque
import time
from typing import Any, Callable, Iterator


def completion_length(ids: list[int], eos: set[int], pad: int | None) -> int:
    for index, token in enumerate(ids):
        if token in eos:
            return index + 1
    end = len(ids)
    while end and pad is not None and ids[end - 1] == pad:
        end -= 1
    return end


def adaptive_batches(items: list[Any], size: int, generate: Callable, oom_error: type[Exception],
                     cleanup: Callable, failures: list[dict]) -> Iterator[tuple[list, list, float]]:
    """Preserve order; split OOM batches only, never based on labels or predictions."""
    if type(size) is not int or size < 1:
        raise ValueError("batch size must be a positive integer")
    pending = deque(items[i:i + size] for i in range(0, len(items), size))
    while pending:
        chunk = pending.popleft()
        started = time.perf_counter()
        failed = False
        try:
            outputs = generate(chunk)
        except oom_error:
            if len(chunk) == 1:
                raise
            failures.append({"batch_size": len(chunk), "generation_seconds": time.perf_counter() - started})
            failed = True
        if failed:
            cleanup_started = time.perf_counter()
            cleanup()  # Outside exception scope so tensor traceback references are released.
            finished = time.perf_counter()
            failures[-1].update(cleanup_seconds=finished - cleanup_started, seconds=finished - started)
            mid = len(chunk) // 2
            pending.appendleft(chunk[mid:])
            pending.appendleft(chunk[:mid])
            continue
        if len(outputs) != len(chunk):
            raise ValueError("Model output count differs from input batch")
        yield chunk, outputs, time.perf_counter() - started
