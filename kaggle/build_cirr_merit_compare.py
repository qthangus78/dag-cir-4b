"""Build two private notebooks covering disjoint halves of CIRR val."""

from __future__ import annotations

import argparse
import hashlib
import json

from build_pinpoint_shared_qwen import ACCELERATOR, COMPETITION, OWNER, write_notebook
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT

SETUP = """from pathlib import Path
import hashlib, json, os, subprocess, sys, torch
assert torch.cuda.is_available() and "RTX PRO 6000" in torch.cuda.get_device_name().upper()
print(torch.cuda.get_device_name(), flush=True)
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/temp/cirr_merit")
wheels, = INPUT.rglob("merit_wheels")
manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")
hub = manifest.parent / "hub"
record = json.loads(manifest.read_text())["Qwen/Qwen3-VL-Reranker-2B"]
assert record["revision"] == "4bd860ac4f15ad1897a214615cccc700f8f71818"
snapshot = hub / "models--Qwen--Qwen3-VL-Reranker-2B" / "snapshots" / record["revision"]
assert all((snapshot / k).stat().st_size == v for k, v in record["files"].items())
libs = WORK / "deps"
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q",
                "--target", str(libs), *map(str, wheels.glob("*.whl"))], check=True)
os.environ.update(HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false")
"""

RUN = """script = CODE / "kaggle/cirr_merit_compare.py"
os.environ["PYTHONPATH"] = os.pathsep.join([str(CODE), str(libs), os.environ.get("PYTHONPATH", "")])
params = dict(source_sha256=SOURCE_SHA, git_commit=GIT_COMMIT, git_dirty=GIT_DIRTY)
cmd = ("from cirr_merit_compare import run; from pathlib import Path; "
       f"run(Path('/kaggle/input'), Path('/kaggle/working/cirr_merit'), {SHARD}, {params!r}, {MIXTURE!r})")
subprocess.run([sys.executable, "-u", "-c", cmd], cwd=script.parent, check=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bce-mix", action="store_true")
    mix = parser.parse_args().bce_mix
    weights = {}
    if mix:
        for percent in (0, 5, 10, 20):
            key = f"bce_mix_{percent}"
            folder = ROOT / "outputs/bce_mix/train" / key
            record = json.loads((folder / "run.json").read_text())
            train = record["config"]["training"]
            if (train["loss"] != "bce" or train["cirr_percent"] != percent or len(record["history"]) != 3
                    or record["mode"] != "train" or record["model_mode"]["fallback_mode"]):
                raise ValueError(f"Invalid mixture checkpoint: {key}")
            data = (folder / "adapter/adapter_model.safetensors").read_bytes()
            weights[key] = hashlib.sha256(data).hexdigest()
            if weights[key] != record["adapter_sha256"]["adapter_model.safetensors"]:
                raise ValueError(f"Adapter digest mismatch: {key}")
    extra = tuple(ROOT / f for f in ("kaggle/cirr_merit_compare.py", "kaggle/shared_qwen_benchmark.py",
                                     "src/training/__init__.py", "src/training/merit_lora.py"))
    payload, digest = source_bundle(extra)
    for shard in range(2):
        slug = f"cs419-cirr-bce-mix-{shard}" if mix else f"cs419-cirr-merit-compare-{shard}"
        output = ROOT / ("outputs/bce_mix" if mix else "outputs/cirr_lora")
        write_notebook(output / slug, OWNER, slug, slug.replace("-", " ").title(), [
            ("code", "setup", f"SHARD = {shard}\nMIXTURE = {weights!r}\n" + SETUP),
            ("code", "source", bootstrap(payload, digest)),
            ("code", "run", RUN),
        ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
            competition_sources=[COMPETITION], dataset_sources=["anhngzv/cirr-cir"],
            kernel_sources=[f"{OWNER}/cs419-{slug_part}" for slug_part in (
                "shared-qwen-inputs", "merit-offline-inputs", "bce-cirr-mix" if mix else "merit-pairwise-lora",
                "cirr-condition-compare")])
    print(digest)


if __name__ == "__main__":
    main()
