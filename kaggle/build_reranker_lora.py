"""Build Bao's private, reproducible Kaggle notebooks for decoder LoRA."""

from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
import lzma
from pathlib import Path
import zipfile

from build_shared_qwen_benchmark import ACCELERATOR, MODELS, PACKAGES, PREPARE, write_notebook
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import ROOT

OWNER = "bonguynvnl"
OUTPUT = ROOT / "artifacts/kaggle/cir-reranker-lora"
INPUTS = "cir-reranker-lora-inputs"
TRAIN = "cir-reranker-lora"
DATA = "cir-reranker-lora-data"
DEPS = (*PACKAGES, "peft==0.22.0")
PEFT = OUTPUT / "v9b/upload/peft-0.22.0-py3-none-any.whl"
PEFT_SHA = "397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b"
SETTINGS = f"MODELS = {MODELS!r}\nPACKAGES = {DEPS!r}\n"
CHECK = '''
import os
import platform

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

files = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*")
         if p.is_file() and ".cache" not in p.parts}
(root / "offline.json").write_text(json.dumps(dict(files=files, python=platform.python_version(),
    packages=PACKAGES), indent=2))
print("Wheel and model hashes recorded", flush=True)
if sys.version_info[:2] == (3, 13):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--find-links",
                           str(root / "wheels"), "--no-deps", "--target", "/kaggle/temp/check", *PACKAGES])
    subprocess.check_call([sys.executable, "-c",
        "import transformers, peft, qwen_vl_utils, faiss, torch; from transformers import Qwen3VLForConditionalGeneration; print(transformers.__version__, peft.__version__, torch.__version__)"],
        env=dict(os.environ, PYTHONPATH="/kaggle/temp/check", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
else:
    print("CPU Python differs. The GPU notebook must verify the cp313 environment before training.")
'''


def write(directory: Path, slug: str, title: str, cells: list[tuple[str, str, str]], **kwargs: object) -> None:
    write_notebook(directory, slug, title, cells, **kwargs)
    path = directory / "kernel-metadata.json"
    meta = json.loads(path.read_bytes())
    meta["id"] = f"{OWNER}/{slug}"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


ENV = '''import time
STARTED = time.monotonic()
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/temp/cir_reranker")
OUTPUT_DIR = Path("/kaggle/working/cir_reranker")
WORK.mkdir(parents=True, exist_ok=True)
print("Environment:", sys.version, torch.__version__, torch.version.cuda,
      "GPU devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
subprocess.run(["nvidia-smi", "-L"], check=False) if shutil.which("nvidia-smi") else print("No NVIDIA driver")
if torch.cuda.device_count() != 1 or sys.version_info[:2] != (3, 13):
    raise RuntimeError("Expected a single GPU and CPython 3.13")
gpu = torch.cuda.get_device_properties(0)
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
print(gpu.name, gpu.total_memory, bf16, len(os.sched_getaffinity(0)), shutil.disk_usage(WORK), flush=True)
if "RTX PRO 6000" not in gpu.name.upper() or not bf16 or shutil.disk_usage(WORK).free < 8*2**30:
    raise RuntimeError("Wrong GPU, missing native BF16 or insufficient workspace")

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

offline, = [p for p in INPUT.rglob("offline.json") if digest(p) == OFFLINE_SHA]
pack, = [p for p in INPUT.rglob("cir_lora.bin") if digest(p) == DATA_SHA]
base = offline.parent
details = json.loads(offline.read_bytes())
for name, checksum in details["files"].items():
    if digest(base / name) != checksum:
        raise ValueError(f"Invalid bundle file {name}")
mounted = json.loads((base / "manifest.json").read_bytes())
if {m:v["revision"] for m,v in mounted.items()} != MODELS or tuple(details["packages"]) != PACKAGES:
    raise ValueError("Changed bundle")
os.environ.update(HF_HUB_CACHE=str(base / "hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", HF_HOME=str(WORK / "hf"))
deps = WORK / "deps"
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
    "--find-links", str(base / "wheels"), "--target", str(deps), *PACKAGES])
'''
INSTALL = """
import base64
import zlib
import lzma
manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")
base = manifest.parent
mounted = json.loads(manifest.read_bytes())
if {m:v["revision"] for m,v in mounted.items()} != MODELS:
    raise ValueError("Wrong shared Qwen bundle")
for model, entry in mounted.items():
    snapshot = base / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / entry["revision"]
    if any((snapshot / name).stat().st_size != size for name, size in entry["files"].items()):
        raise ValueError(model)
wheel = WORK / WHEEL
wheel.write_bytes(lzma.decompress(base64.b64decode(WHEEL_BYTES, validate=True)))
if digest(wheel) != PEFT_SHA:
    raise ValueError(wheel)
OFFLINE_SHA = hashlib.sha256((digest(manifest)+PEFT_SHA).encode()).hexdigest()
os.environ.update(HF_HUB_CACHE=str(base / "hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", HF_HOME=str(WORK / "hf"))
deps = WORK / "deps"
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links",
                       str(base / "wheels"), "--find-links", str(WORK), "--target", str(deps), *PACKAGES])
"""
EXECUTE = '''resume = None
from src.submission.config_trace import load_traced_config
training_yamls = [load_traced_config(path.relative_to(CODE), root=CODE)[1]
                  for path in sorted((CODE / "configs").glob("*.yaml"))]
provenance = dict(commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA,
                  training_yamls=training_yamls,
                  data_sha256=DATA_SHA, offline_sha256=OFFLINE_SHA, native_bf16=bf16)
command = [sys.executable, "-u", "-c",
    "from __TRAIN_MODULE__ import run; from pathlib import Path; import sys,json; "
    "run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),float(sys.argv[4]),"
    "json.loads(sys.argv[5]),Path(sys.argv[6]) if sys.argv[6] else None)",
    str(root), str(OUTPUT_DIR), str(WORK), str(STARTED), json.dumps(provenance), str(resume or "")]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (CODE, CODE/"kaggle", deps))))
try:
    subprocess.run(command, env=env, check=True, timeout=max(1, 417*60 - (time.monotonic() - STARTED)))
except subprocess.TimeoutExpired:
    print("Time limit reached. Retaining the last verified checkpoint.", flush=True)
'''


def peft_wheel() -> str:
    """Notebook settings that embed the PEFT wheel, for notebooks without Internet."""
    raw = BytesIO()
    with zipfile.ZipFile(PEFT) as source, zipfile.ZipFile(raw, "w") as dest:
        for name in source.namelist():
            dest.writestr(zipfile.ZipInfo(name), source.read(name))
    digest = hashlib.sha256(raw.getvalue()).hexdigest()
    wheel = base64.b64encode(lzma.compress(raw.getvalue())).decode()
    return f"WHEEL={PEFT.name!r}\nPEFT_SHA={digest!r}\nWHEEL_BYTES={wheel!r}\n"


def offline_install() -> str:
    """Notebook cell that checks the mounted Qwen bundle and installs the embedded PEFT wheel."""
    return peft_wheel() + INSTALL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    write(OUTPUT / "inputs", INPUTS, "CIR Reranker LoRA Inputs", [
        ("code", "settings", SETTINGS),
        ("code", "download", PREPARE),
        ("code", "offline-check", CHECK),
    ], enable_internet=True)


if __name__ == "__main__":
    main()
