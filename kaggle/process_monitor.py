"""Heartbeat, stack diagnostics and scoped process cleanup for long notebook jobs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any


def process_status(pid: int) -> dict[str, Any]:
    try:
        import psutil
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
        result = []
        for proc in processes:
            try:
                cpu = proc.cpu_times()
                io = proc.io_counters()
                result.append({"pid": proc.pid, "status": proc.status(),
                               "cpu_seconds": round(cpu.user + cpu.system, 2),
                               "rss_mib": round(proc.memory_info().rss / 2**20, 1),
                               "read_bytes": io.read_bytes, "read_chars": getattr(io, "read_chars", None)})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return {"processes": result}
    except Exception as exc:
        return {"pid": pid, "monitor_note": f"{type(exc).__name__}: {exc}"}


def stop_process_group(process: subprocess.Popen[Any]) -> None:
    """Stop only the process group started by run_monitored, including grandchildren."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # Parent exit alone does not prove its grandchildren exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        import psutil
        try:
            root = psutil.Process(process.pid)
            victims = [*root.children(recursive=True), root]
        except psutil.NoSuchProcess:
            return
        for proc in victims:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(victims, timeout=5)
        for proc in alive:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass


def run_monitored(command: list[str], env: dict[str, str], output: Path, interval: float = 15) -> None:
    """Read stdout without blocking heartbeats; cancel terminates owned descendants."""
    output.mkdir(parents=True, exist_ok=True)
    child_env = dict(env, CIR_TRACEBACK_INTERVAL="90", PYTHONUNBUFFERED="1")
    events: queue.Queue[str | None] = queue.Queue()
    started = time.monotonic()
    process = subprocess.Popen(command, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", start_new_session=os.name == "posix")

    def reader() -> None:
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)

    reading = threading.Thread(target=reader, daemon=True)
    reading.start()
    print(f"[watch] started pid={process.pid}; heartbeat every {interval}s", flush=True)
    last = time.monotonic()
    try:
        with (output / "console.log").open("a", encoding="utf-8") as log:
            finished = False
            while not finished:
                try:
                    line = events.get(timeout=min(interval, 1.0))
                    if line is None:
                        finished = True
                    else:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                except queue.Empty:
                    pass
                if time.monotonic() - last >= interval:
                    status = {"elapsed_seconds": round(time.monotonic() - started, 1),
                              **process_status(process.pid)}
                    line = "[watch] " + json.dumps(status) + "\n"
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    (output / "process_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
                    last = time.monotonic()
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
    except BaseException:
        stop_process_group(process)
        raise
    finally:
        reading.join(timeout=1)
        if not reading.is_alive():
            process.stdout.close()
