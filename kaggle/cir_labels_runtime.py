"""Locate the CIRR and Qwen inputs and validate the Kaggle GPU."""
from __future__ import annotations

from pathlib import Path
import sys

from cir_labels_core import read_json


INPUT = Path("/kaggle/input")


def find_cirr() -> Path:
    guesses = [INPUT / "datasets" / "anhngzv" / "cirr-cir", INPUT / "cirr-cir"]
    for parent in guesses:
        for ancestor in (parent / "CIRR", parent / "CIRR" / "cirr", parent):
            if (ancestor / "captions" / "cap.rc2.train.json").is_file():
                return ancestor
    for path in sorted(INPUT.glob("**/cap.rc2.train.json")):
        candidate = path.parent.parent
        if path.is_file() and (candidate / "image_splits" / "split.rc2.train.json").is_file():
            return candidate
    raise FileNotFoundError("Attach Kaggle dataset anhngzv/cirr-cir (official train and val layout)")


def find_qwen(model_size: str) -> Path:
    matches = sorted(path for path in INPUT.glob(f"**/qwen-3-vl/**/{model_size}-instruct/1")
                     if (path / "config.json").is_file())
    if len(matches) != 1:
        raise FileNotFoundError(f"Attach qwen-lm/qwen-3-vl/Transformers/{model_size}-instruct/1; found {matches}")
    return matches[0]


def validate_weights(root: Path, expected_model_type: str | None = None) -> None:
    config = read_json(root / "config.json")
    if expected_model_type and config.get("model_type") != expected_model_type:
        raise ValueError(f"Unexpected model type in {root}")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(read_json(index)["weight_map"].values()))
    else:
        names = [path.name for path in root.glob("*.safetensors")]
    if not names or any(not (root / name).is_file() or (root / name).stat().st_size == 0 for name in names):
        raise ValueError(f"Missing local weight files or shards under {root}")


def cuda_info() -> dict:
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Kaggle RTX PRO 6000 with CUDA BF16 is required")
    properties = torch.cuda.get_device_properties(0)
    if "rtx pro 6000" not in properties.name.lower() or properties.total_memory < 90 * 2**30:
        raise RuntimeError(f"Expected RTX PRO 6000 96 GB, got {properties.name} ({properties.total_memory / 2**30:.1f} GiB)")
    matrix = torch.ones((32, 32), device="cuda:0", dtype=torch.bfloat16)
    if (matrix @ matrix)[0, 0].item() != 32:
        raise RuntimeError("RTX PRO 6000 BF16 CUDA smoke test failed")
    info = {"gpu": properties.name, "vram_gib": properties.total_memory / 2**30, "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda), "python": sys.version.split()[0],
            "bf16_matmul": "passed", "internet": False}
    print(f"GPU validation: {info}", flush=True)
    return info
