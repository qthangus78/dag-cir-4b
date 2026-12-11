"""Shared bootstrap helpers for online T4 and offline RTX teacher notebooks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import Any, Callable

from offline_assets import component_roots, file_hash, locate_component, verify_component
from process_monitor import run_monitored


def find_model(inputs: Path, model_name: str, explicit: str | None = None) -> Path:
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = []
        for root in component_roots(inputs, "teacher-model"):
            candidates.extend([root, root / "model", root / "qwen3vl32b/model"])
    found = set()
    for root in candidates:
        marker = root / "teacher_snapshot.json"
        if marker.is_file():
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            if metadata.get("model") == model_name:
                found.add(root.resolve())
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one unpacked {model_name} snapshot, found {sorted(map(str, found))}. "
                                "Attach the model Dataset or set MODEL_PATH to its model directory.")
    return found.pop()


def install_overlay(code: Path, inputs: Path, work: Path, offline: bool, logs: Path,
                    runner: Callable[..., None] | None = None) -> dict[str, str]:
    """Install a complete pinned non-torch overlay for child processes only."""
    lock = code / "kaggle/teacher-requirements.txt"
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if tag not in {"cp311", "cp312", "cp313"}:
        raise RuntimeError(f"Unsupported Kaggle Python {tag}; prepared wheels support 3.11/3.12/3.13")
    destination = work / "teacher_packages" / tag / file_hash(lock)[:16]
    marker = destination / ".installation_complete"
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
               "--only-binary=:all:", "--target", str(destination), "-r", str(lock)]
    if offline:
        component = locate_component(inputs, work, "teacher-deps")
        verify_component(component, "teacher-deps")
        wheels = component / "wheels" / tag
        if (wheels / "requirements.txt").read_bytes() != lock.read_bytes():
            raise ValueError("Code and dependency Dataset have different requirement locks")
        command += ["--no-index", "--find-links", str(wheels)]
    if not marker.exists():
        # A prior interrupted install must not be treated as complete. --upgrade
        # replaces its partial files within this dedicated overlay only.
        (runner or run_monitored)(command + ["--upgrade"], dict(os.environ, PYTHONIOENCODING="utf-8"), logs / "install")
        marker.write_text(file_hash(lock), encoding="ascii")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="NO")
    env["PYTHONPATH"] = os.pathsep.join([str(destination), str(code), str(code / "kaggle")])
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
    return env


def preflight(code: Path, profile: str, env: dict[str, str], logs: Path,
              config_name: str = "configs/offline_teacher_benchmark.yaml",
              runner: Callable[..., None] | None = None) -> dict[str, Any]:
    report = logs / "preflight.json"
    command = [sys.executable, "-B", "-u", str(code / "kaggle/teacher_notebook_runtime.py"),
               "--config", str(code / config_name),
               "--profile", profile, "--report", str(report)]
    (runner or run_monitored)(command, env, logs / "preflight_console")
    return json.loads(report.read_text(encoding="utf-8"))


def prepare_online_model(code: Path, profile: str, env: dict[str, str], logs: Path) -> Path:
    root = Path(tempfile.gettempdir()) / "cirr_teacher_models" / profile
    root.mkdir(parents=True, exist_ok=True)
    # Download directly to temp, not notebook output or a second model cache.
    if not (root / "teacher_snapshot.json").exists() and shutil.disk_usage(root).free < 22 * 2**30:
        raise OSError("Need at least 22 GiB free temporary disk for the 8B snapshot")
    run_monitored([sys.executable, "-B", "-u", str(code / "scripts/verify_teacher_snapshot.py"),
                   "--profile", profile, "--local-dir", str(root)], env, logs / "model_prepare")
    return root


def run_benchmark(code: Path, data: Path, model: Path, profile: str, limit: int | None,
                  output: Path, logs: Path, env: dict[str, str],
                  config_name: str = "configs/offline_teacher_benchmark.yaml") -> None:
    if limit is not None and limit < 1:
        raise ValueError("LIMIT_QUERIES must be positive; start with 32")
    command = [sys.executable, "-B", "-u", str(code / "scripts/benchmark_cirr_teacher.py"),
                   "--config", str(code / config_name),
                   "--profile", profile, "--data-dir", str(data), "--model-path", str(model),
                   "--output-dir", str(output)]
    if limit is not None:
        command += ["--limit-queries", str(limit)]
    run_monitored(command, env, logs / "benchmark")


def results_zip(output: Path, logs: Path) -> Path:
    archive = output.with_name(output.name + "_results.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as stream:
        for root in (output, logs):
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    stream.write(path, root.name + "/" + path.relative_to(root).as_posix())
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Fresh-process Kaggle teacher preflight")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ["USE_HUB_KERNELS"] = "NO"
    import importlib.metadata
    import yaml
    profile = yaml.safe_load(args.config.read_text(encoding="utf-8"))["profiles"][args.profile]
    report: dict[str, Any] = {"profile": args.profile, "python": sys.version, "gpus": [], "packages": {}, "issues": []}
    try:
        import torch
        from packaging.version import Version
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import accelerate
        for name in ("torch", "torchvision", "transformers", "accelerate", "huggingface-hub", "numpy", "Pillow"):
            try:
                report["packages"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                report["packages"][name] = None
        if Version(torch.__version__.split("+")[0]) < Version("2.6"):
            raise RuntimeError("Kaggle must supply torch>=2.6; the wheel overlay does not replace CUDA torch")
        if not torch.cuda.is_available() or torch.cuda.device_count() < len(profile["gpu_memory_gib"]):
            raise RuntimeError(f"Profile requires {len(profile['gpu_memory_gib'])} CUDA GPU(s)")
        dtype = getattr(torch, profile["dtype"])
        for index, budget in enumerate(profile["gpu_memory_gib"]):
            properties = torch.cuda.get_device_properties(index)
            if properties.total_memory < budget * 2**30:
                raise RuntimeError(f"GPU {index} has insufficient VRAM for selected profile")
            with torch.cuda.device(index):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Selected GPU does not support BF16")
                x = torch.ones((32, 32), device=f"cuda:{index}", dtype=dtype)
                if not torch.isfinite(x @ x).all().item():
                    raise RuntimeError("CUDA matrix kernel returned nonfinite values")
                torch.cuda.synchronize(index)
            report["gpus"].append({"index": index, "name": properties.name,
                                   "vram_gib": properties.total_memory / 2**30, "kernel": "PASS"})
    except Exception as exc:
        report["issues"].append(f"{type(exc).__name__}: {exc}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["issues"]:
        raise RuntimeError("Kaggle environment preflight failed; see preflight.json")


if __name__ == "__main__":
    main()
