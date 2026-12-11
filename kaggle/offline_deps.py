"""Kaggle kernel: download pip wheels + Hugging Face weights for internet-off GPU kernels.

Built by `scripts/kaggle_package.py --job deps`. Runs on CPU with internet on and keeps
everything in its output, which an internet-off kernel attaches as a kernel source
(`--offline-deps <owner>/<slug>`). Only public open-weight models are fetched (CR-01).

Output layout (/kaggle/working/deps):
  cs419_offline_deps.json   manifest: pinned packages, model revisions, python version
  wheels/                   `pip download` of the pinned packages and their dependencies
  hf_hub/models--<org>--<name>/{refs/main, snapshots/<sha>/...}
                            a Hugging Face hub cache with real files (no symlinks, no
                            blobs), usable read-only through HF_HUB_CACHE + HF_HUB_OFFLINE.
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

OUT = Path("/kaggle/working/deps")
EMBEDDED_JOB: dict | None = None  # filled in by scripts/kaggle_package.py (Kaggle uploads only this file)
# Formats the pipeline never loads (it reads safetensors + configs + remote code).
IGNORE = ["*.bin", "*.onnx", "*.msgpack", "*.h5", "*.ot", "*.pt", "*.pth", "*.gguf", "onnx/*", "openvino/*"]


def main() -> None:
    job = EMBEDDED_JOB or json.loads(Path(__file__).with_name("job.json").read_text(encoding="utf-8"))
    shutil.rmtree(OUT, ignore_errors=True)
    wheels = OUT / "wheels"
    wheels.mkdir(parents=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", str(wheels), *job["pinned"]], check=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import snapshot_download

    hub = OUT / "hf_hub"
    tmp = Path("/tmp/hf_dl")
    revisions: dict[str, str] = {}
    for repo in job["models"]:
        snap = Path(snapshot_download(repo, cache_dir=str(tmp), ignore_patterns=IGNORE))
        sha = snap.name
        repo_dir = hub / f"models--{repo.replace('/', '--')}"
        (repo_dir / "refs").mkdir(parents=True)
        (repo_dir / "refs" / "main").write_text(sha, encoding="utf-8")
        # Dereference the blob symlinks: Kaggle outputs keep plain files only.
        shutil.copytree(snap, repo_dir / "snapshots" / sha, symlinks=False)
        revisions[repo] = sha
        print(f"[deps] {repo} @ {sha}: {sum(f.stat().st_size for f in snap.rglob('*') if f.is_file()) / 1e9:.2f} GB")
    shutil.rmtree(tmp, ignore_errors=True)

    manifest = {
        "pinned": job["pinned"],
        "models": revisions,
        "python": platform.python_version(),
        "wheels": sorted(p.name for p in wheels.iterdir()),
    }
    (OUT / "cs419_offline_deps.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
