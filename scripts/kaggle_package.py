"""CLI Script: build the Kaggle upload bundle (code dataset + kernel) for one job.

Writes, without uploading anything:
  <out>/code/    src/, scripts/, configs/, requirements.txt + dataset-metadata.json
  <out>/kernel/  generated run_bge.py + job.json + kernel-metadata.json
and prints the `kaggle` commands that upload them (private dataset, private kernel,
GPU + internet on; models are downloaded from the public Hugging Face hub).

The CIRR images come from the public Kaggle mirror `anhngzv/cirr-cir`
(declared in docs/report/README.md). No dataset, checkpoint or secret is bundled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CIRR_MIRROR = "anhngzv/cirr-cir"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.local.*")

# Embed the job in the generated script so the kernel needs no auxiliary files.
LAUNCH = """import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

inputs = Path('/kaggle/input')
work = Path('/kaggle/working')
code = next((p.parent.parent for p in inputs.rglob('scripts/run_retrieval.py')), None)
if code is None:
    packed = next(inputs.rglob('scripts.zip')).parent
    code = work / 'code'
    for folder in ('scripts', 'src', 'configs'):
        with ZipFile(packed / (folder + '.zip')) as archive:
            archive.extractall(code / folder)
cirr = next(inputs.rglob('cirr/captions')).parent
images = 'dev' if job['split'] == 'val' else 'test1'
if not (cirr / images).is_dir() and (cirr.parent / images).is_dir():
    # The mirror may mount images next to the directory containing the split files.
    overlay = TemporaryDirectory()
    root = Path(overlay.name)
    for name in ('captions', 'image_splits'):
        (root / name).symlink_to(cirr / name, target_is_directory=True)
    (root / images).symlink_to(cirr.parent / images, target_is_directory=True)
    cirr = root
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1',
                'accelerate==1.16.0', 'qwen-vl-utils==0.0.14', 'faiss-cpu==1.16.0',
                'safetensors==0.8.0'], check=True)
cmd = [sys.executable, str(code / 'scripts/kaggle_run.py'),
       '--config', str(code / job['config']), '--dataset-type', job['dataset_type'],
       '--data-dir', str(cirr), '--split', job['split'],
       '--index-dir', str(work / 'out' / ('index_' + job['split'])),
       '--output-dir', str(work / 'out' / job['name']),
       '--top-k', str(job['top_k']), '--shard', job['shard']]
if job['score_full_pool']:
    cmd.append('--score-full-pool')
subprocess.run(cmd, cwd=code, check=True, env=dict(os.environ, HF_HOME='/tmp/hf'))
"""


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Kaggle code dataset + kernel for one job.")
    p.add_argument("--username", required=True, help="Your Kaggle username (owner of the dataset/kernel).")
    p.add_argument("--name", required=True, help="Job name, e.g. p1fp16_val_shard0of14.")
    p.add_argument("--config", required=True, help="Config path relative to the repo, e.g. configs/....yaml.")
    p.add_argument("--split", default="val", choices=["val", "test1"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--score-full-pool", action="store_true")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--code-slug", default="cs419-cir-code")
    p.add_argument("--kernel-slug", default="cs419-cir-run")
    p.add_argument("--machine-shape", default="NvidiaTeslaT4", help="Kaggle accelerator (T4 x2).")
    p.add_argument("--out", default=str(ROOT / "outputs" / "kaggle_bundle"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    if not (ROOT / args.config).is_file():
        raise SystemExit(f"Config not found: {args.config}")
    out = Path(args.out).resolve()
    bases = (ROOT / "outputs", Path(tempfile.gettempdir()).resolve())
    if not any(out != base and out.is_relative_to(base) for base in bases):
        raise SystemExit(f"--out must be a folder strictly inside outputs/ (it is wiped first): {out}")
    code, kernel = out / "code", out / "kernel"
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / sub, code / sub, ignore=IGNORE)
    shutil.copy2(ROOT / "requirements.txt", code / "requirements.txt")
    (code / "dataset-metadata.json").write_text(
        json.dumps(
            {"title": args.code_slug, "id": f"{args.username}/{args.code_slug}", "licenses": [{"name": "other"}]},
            indent=2,
        ),
        encoding="utf-8",
    )

    kernel.mkdir(parents=True)
    job = {
        "name": args.name,
        "config": args.config.replace("\\", "/"),
        "dataset_type": "cirr",
        "split": args.split,
        "shard": args.shard,
        "score_full_pool": bool(args.score_full_pool),
        "top_k": args.top_k,
    }
    (kernel / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    (kernel / "run_bge.py").write_text(f"job = {job!r}\n" + LAUNCH, encoding="utf-8")
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.username}/{args.kernel_slug}",
                "title": args.kernel_slug,
                "code_file": "run_bge.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": args.machine_shape,
                "dataset_sources": [f"{args.username}/{args.code_slug}", CIRR_MIRROR],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    kid = f"{args.username}/{args.kernel_slug}"
    print(f"[kaggle_package] bundle in {out}  (job: {json.dumps(job)})")
    print("Upload (first time `datasets create`, afterwards `datasets version -m <msg>`):")
    print(f"  kaggle datasets create -p {code} --dir-mode zip")
    print(f"  kaggle kernels push -p {kernel}")
    print(f"  kaggle kernels status {kid}")
    print(f"  kaggle kernels output {kid} -p outputs/kaggle_runs/{args.name}")
    return out


if __name__ == "__main__":
    main()
