"""Build private Kaggle notebooks for the full CIRR shared-Qwen benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT, notebook_document

ACCELERATOR = "NvidiaRtxPro6000"
OWNER = "thngtrnnhquc"
INPUT_SLUG = "cirr-shared-qwen-benchmark-inputs"
RUN_SLUG = "cirr-shared-qwen-full-benchmark"
OUTPUT = ROOT / "artifacts/kaggle/cirr-shared-qwen-full-benchmark"
MODELS = {
    "Qwen/Qwen3-VL-Embedding-2B": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    "Qwen/Qwen3-VL-Reranker-2B": "4bd860ac4f15ad1897a214615cccc700f8f71818",
}
PACKAGES = (
    "transformers==5.24.1", "qwen-vl-utils==0.0.14", "faiss-cpu==1.12.0",
    "accelerate>=1.12,<2", "safetensors>=0.5.3", "huggingface-hub>=1.10,<2",
    "tokenizers>=0.22,<0.24", "av", "regex", "sentencepiece", "hf-xet",
)
PREPARE = '''from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

root = Path("/kaggle/working/shared_qwen_inputs")
root.mkdir(parents=True, exist_ok=True)

def prepare_model(item):
    model, revision = item
    folder = root / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / revision
    snapshot_download(model, revision=revision, local_dir=folder,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"])
    files = {p.relative_to(folder).as_posix(): p.stat().st_size for p in folder.glob("*") if p.is_file()}
    if not files.get("config.json") or sum(n for name, n in files.items() if name.endswith(".safetensors")) < 10**9:
        raise RuntimeError(f"Incomplete checkpoint {model}@{revision}")
    print(f"Staged {model}@{revision}", flush=True)
    return model, {"revision": revision, "files": files}

with ThreadPoolExecutor(max_workers=2) as pool:
    models = dict(pool.map(prepare_model, MODELS.items()))
subprocess.check_call([sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
    "--python-version", "3.13", "--implementation", "cp", "--abi", "cp313",
    "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux2014_x86_64",
    "--platform", "manylinux_2_17_x86_64", "--dest", str(root / "wheels"), *PACKAGES])
(root / "manifest.json").write_text(json.dumps(models, indent=2), encoding="utf-8")
'''
_SETUP_INPUTS = '''import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/temp/shared_qwen_benchmark")
OUTPUT = Path("/kaggle/working/cirr_shared_qwen_benchmark")
inputs = sorted(INPUT.rglob("shared_qwen_inputs/manifest.json"))
if len(inputs) != 1:
    raise RuntimeError(f"Expected one pinned benchmark checkpoint bundle, found {inputs}")
bundle = inputs[0].parent
manifest = json.loads(inputs[0].read_text(encoding="utf-8"))
'''
_VERIFY_AND_INSTALL = '''if {name: data["revision"] for name, data in manifest.items()} != MODELS:
    raise RuntimeError("Staged model IDs or revisions differ from the benchmark settings")
for model, entry in manifest.items():
    snapshot = bundle / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / entry["revision"]
    if any((snapshot / name).stat().st_size != size for name, size in entry["files"].items()):
        raise RuntimeError(f"Incomplete mounted snapshot for {model}")
os.environ["HF_HUB_CACHE"] = str(bundle / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--disable-pip-version-check",
                       "--find-links", str(bundle / "wheels"), "-q", *PACKAGES])
'''
SETUP = _SETUP_INPUTS + _VERIFY_AND_INSTALL
# Replay uses only the required snapshots, even when the mount includes other models.
REPLAY_SETUP = _SETUP_INPUTS + "manifest = {name: manifest[name] for name in MODELS}\n" + _VERIFY_AND_INSTALL

RUN = '''import yaml

mounts = sorted(p.parent.parent for p in INPUT.rglob("cap.rc2.val.json")
                if (p.parent.parent / "image_splits/split.rc2.train.json").is_file())
if len(mounts) != 1:
    raise RuntimeError(f"Expected one complete CIRR mount, found {mounts}")
cfg = yaml.safe_load((CODE / "configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf-8"))
cfg["retriever"].update(dtype="bfloat16", image_loader_workers=IMAGE_LOADER_WORKERS)
cfg["index"]["batch_size"] = GALLERY_BATCH_SIZE
cfg["reranker"].update(dtype="bfloat16", batch_size=RERANK_BATCH_SIZE, prefetch_batches=True)
runtime = runpy.run_path(str(CODE / "kaggle/shared_qwen_benchmark.py"))
runtime["run_benchmark"](mounts[0], OUTPUT, cfg, {
    "source_sha256": SOURCE_SHA, "git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY,
    "checkpoint_manifest_sha256": hashlib.sha256(inputs[0].read_bytes()).hexdigest(),
}, query_batch_size=QUERY_BATCH_SIZE)
'''


def write_notebook(directory: Path, slug: str, title: str, cells: list[tuple[str, str, str]], **metadata: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{slug}.ipynb"
    for kind, name, source in cells:
        if kind == "code":
            compile(source, f"<notebook {name}>", "exec")
    (directory / filename).write_text(json.dumps(notebook_document(cells), ensure_ascii=False, indent=1), encoding="utf-8")
    settings = {"id": f"{OWNER}/{slug}", "title": title, "code_file": filename, "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, **metadata}
    (directory / "kernel-metadata.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


def write_inputs(directory: Path) -> None:
    write_notebook(directory, INPUT_SLUG, "CIRR Shared Qwen Benchmark Inputs", [
        ("code", "settings", f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\n"),
        ("code", "prepare", PREPARE),
    ], enable_internet=True)


def write_benchmark(directory: Path) -> None:
    payload, fingerprint = source_bundle((Path(__file__).resolve(), ROOT / "kaggle/shared_qwen_benchmark.py"))
    write_notebook(directory, RUN_SLUG, "CIRR Shared Qwen Full Benchmark", [
        ("markdown", "title", "# CIRR shared Qwen full benchmark\n\nGallery train and val, all val queries, rankings and metrics."),
        ("code", "settings", f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\n"
         "GALLERY_BATCH_SIZE = 64\nQUERY_BATCH_SIZE = 32\nRERANK_BATCH_SIZE = 25\nIMAGE_LOADER_WORKERS = 4\n"),
        ("code", "setup", SETUP),
        ("code", "pipeline-source", bootstrap(payload, fingerprint)),
        ("code", "benchmark", RUN),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], dataset_sources=["anhngzv/cirr-cir"],
       kernel_sources=[f"{OWNER}/{INPUT_SLUG}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    write_inputs(args.output / "inputs")
    if not args.inputs_only:
        write_benchmark(args.output / "run")


if __name__ == "__main__":
    main()
