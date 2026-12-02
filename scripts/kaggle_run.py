"""CLI Script: run the two-phase pipeline on a multi-GPU box (e.g. Kaggle 2xT4) in one call.

stage1 (GPU 0) -> one `--phase rerank` process per GPU -> `--phase fuse`. Every step
is a plain `scripts/run_retrieval.py` call, so the cache integrity checks, strict
mode (no fallback models) and diagnostics are exactly those of a local run
(REQ CR-06). A step that fails stops the run.

`--shard i/n` restricts the run to that CIRR subset. With k GPUs, GPU j scores
shard (i + j*n)/(n*k); together these k sub-shards are exactly shard i/n, so
`--phase fuse --shard i/n` finds every score it needs.

Precision: bf16 runs at full speed only on compute capability >= 8.0 (T4 is 7.5,
P100 6.0). On such GPUs a bf16 config is refused: use a float16 config. Its scores
are a different method (dtype is part of the reranker fingerprint) and must be
validated against the bf16 run on CIRR val before they are used or reported.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN = str(ROOT / "scripts" / "run_retrieval.py")

import yaml


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="stage1 -> per-GPU rerank shards -> fuse.")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset-type", choices=["cirr", "pinpoint"], default="cirr")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test1"])
    p.add_argument("--index-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--work-dir", default=None, help="Default: <output-dir>/work.")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--shard", default="0/1", help="'i/n': only this query subset (CIRR).")
    p.add_argument("--score-full-pool", action="store_true", help="CIRR tuning/validation only.")
    p.add_argument("--gpus", type=int, default=None, help="Default: all visible GPUs.")
    p.add_argument("--skip-fuse", action="store_true")
    return p.parse_args(argv)


def _gpu_report() -> dict[str, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - the box must have torch
        raise SystemExit(f"torch/transformers missing: {exc}") from None
    gpus = [
        {
            "name": torch.cuda.get_device_name(i),
            "capability": list(torch.cuda.get_device_capability(i)),
            "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 1),
        }
        for i in range(torch.cuda.device_count())
    ]
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpus": gpus,
    }


def _check_precision(cfg: dict[str, Any], gpus: list[dict[str, Any]]) -> None:
    dtypes = {
        str(cfg.get("retriever", {}).get("dtype", "bfloat16")),
        str(cfg.get("reranker", {}).get("dtype", "bfloat16")),
    }
    slow = [g["name"] for g in gpus if tuple(g["capability"]) < (8, 0)]
    if "bfloat16" in dtypes and slow:
        raise SystemExit(
            f"The config uses bfloat16 but {slow} have compute capability < 8.0 (no bf16 "
            f"tensor cores). Use a float16 config and validate it against bf16 on CIRR val."
        )


def sub_shards(shard_i: int, shard_n: int, k: int) -> list[str]:
    """Split shard i/n over k processes: process j takes (i + j*n)/(n*k)."""
    return [f"{shard_i + j * shard_n}/{shard_n * k}" for j in range(k)]


def _run(cmd: list[str], log: Path, gpu: int | None) -> subprocess.Popen:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"[kaggle_run] {'GPU ' + str(gpu) if gpu is not None else 'CPU'}: {' '.join(cmd[1:])}  > {log}", flush=True)
    fh = log.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT)


def _wait(procs: list[tuple[subprocess.Popen, Path]]) -> None:
    failed = [log for proc, log in procs if proc.wait() != 0]
    if failed:
        tails = "\n".join(f"--- {log} ---\n" + log.read_text(encoding="utf-8", errors="replace")[-2000:] for log in failed)
        raise SystemExit(f"[kaggle_run] step failed:\n{tails}")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.output_dir)
    work = Path(args.work_dir) if args.work_dir else out / "work"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    report = _gpu_report()
    (out / "kaggle_env.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[kaggle_run] {json.dumps(report)}", flush=True)
    if not report["gpus"]:
        raise SystemExit("No GPU visible.")
    _check_precision(cfg, report["gpus"])
    k = min(args.gpus or len(report["gpus"]), len(report["gpus"]))
    shard_i, shard_n = (int(v) for v in args.shard.split("/"))

    common = ["--config", args.config, "--output-dir", str(out), "--work-dir", str(work)]
    data = ["--dataset-type", args.dataset_type, "--data-dir", args.data_dir, "--split", args.split,
            "--top-k", str(args.top_k)]

    if not (work / "stage1_meta.json").exists():
        cmd = [sys.executable, RUN, "--phase", "stage1", *common, *data, "--index-dir", args.index_dir]
        _wait([(_run(cmd, logs / "stage1.log", 0), logs / "stage1.log")])
    else:
        print(f"[kaggle_run] stage1 cache found in {work}; run_retrieval checks it matches the config.")

    if cfg.get("reranker", {}).get("enabled", True):
        procs = []
        for j, sub in enumerate(sub_shards(shard_i, shard_n, k)):
            cmd = [sys.executable, RUN, "--phase", "rerank", *common, "--shard", sub]
            if args.score_full_pool:
                cmd.append("--score-full-pool")
            log = logs / f"rerank_{sub.replace('/', '-of-')}.log"
            procs.append((_run(cmd, log, j), log))
        _wait(procs)

    if not args.skip_fuse:
        cmd = [sys.executable, RUN, "--phase", "fuse", *common, *data]
        if shard_n > 1:
            cmd += ["--shard", args.shard]
        _wait([(_run(cmd, logs / "fuse.log", None), logs / "fuse.log")])
        print((logs / "fuse.log").read_text(encoding="utf-8", errors="replace")[-3000:])
    print(f"[kaggle_run] done -> {out}")


if __name__ == "__main__":
    main()
