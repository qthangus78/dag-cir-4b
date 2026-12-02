"""Kaggle kernel entry point: install pinned deps, locate inputs, run scripts/kaggle_run.py.

Built into outputs/kaggle_bundle/kernel/ by scripts/kaggle_package.py together with
job.json (which config / split / shard to run). Results land in /kaggle/working/out
and are kept as the kernel's output. No proprietary API is used (CR-02): models come
from the public Hugging Face hub.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

# Same versions as the laptop runs logged in docs/experiments (torch comes from the
# Kaggle image and is recorded in kaggle_env.json).
PINNED = [
    "transformers==5.24.1",
    "accelerate==1.16.0",
    "qwen-vl-utils==0.0.14",
    "faiss-cpu==1.16.0",
    "safetensors==0.8.0",
]
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def _find(marker: str) -> Path:
    """First directory under /kaggle/input that contains `marker` (mount paths vary)."""
    for hit in sorted(INPUT.glob(f"**/{marker}")):
        return hit.parent
    raise SystemExit(f"'{marker}' not found under {INPUT}; attach the dataset to the kernel.")


def _code_dir() -> Path:
    src = WORK / "code"
    if (src / "scripts" / "run_retrieval.py").exists():
        return src
    try:
        root = _find("scripts/run_retrieval.py").parent
        shutil.copytree(root, src, dirs_exist_ok=True)
    except SystemExit:
        # Uploaded with --dir-mode zip and not unpacked by Kaggle.
        root = _find("scripts.zip")
        src.mkdir(parents=True, exist_ok=True)
        for z in root.glob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(src / z.stem)
        for f in root.iterdir():
            if f.is_file() and f.suffix != ".zip":
                shutil.copy2(f, src / f.name)
    return src


def main() -> None:
    job = json.loads((Path(__file__).with_name("job.json")).read_text(encoding="utf-8"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINNED], check=True)
    code = _code_dir()
    cirr = _find("cirr/captions").parent  # .../CIRR (has cirr/, dev/, test1/, ...)
    out = WORK / "out" / job["name"]
    cmd = [
        sys.executable, str(code / "scripts" / "kaggle_run.py"),
        "--config", str(code / job["config"]),
        "--dataset-type", job.get("dataset_type", "cirr"),
        "--data-dir", str(cirr),
        "--split", job["split"],
        "--index-dir", str(WORK / "out" / f"index_{job['split']}"),
        "--output-dir", str(out),
        "--top-k", str(job.get("top_k", 50)),
        "--shard", job.get("shard", "0/1"),
    ]
    if job.get("score_full_pool"):
        cmd.append("--score-full-pool")
    # Model weights go to /tmp: not part of the kernel output.
    subprocess.run(cmd, check=True, cwd=code, env={**os.environ, "HF_HOME": "/tmp/hf"})


if __name__ == "__main__":
    main()
