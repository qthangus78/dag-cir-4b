"""Build a private, GPU-ready notebook containing only the relevant source files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "configs/shared_qwen_huy_phuc.yaml", "configs/merit_pairwise_lora.yaml",
    "src/__init__.py", "src/data/__init__.py", "src/models/__init__.py", "src/training/__init__.py",
    "src/data/schemas.py", "src/data/merit_pairs.py", "src/training/merit_lora.py",
    "src/models/shared_qwen.py", "src/models/backbones.py", "src/models/param_auditor.py",
    "src/models/reranker.py", "scripts/train_merit_lora.py",
)


def notebook(drive_id: str | None = None) -> dict[str, Any]:
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in FILES}
    cells = [
        """import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "Use a BF16 GPU"
print(torch.cuda.get_device_name())""",
        "%pip install -q transformers==4.57.6 peft==0.18.1 qwen-vl-utils==0.0.14 gdown==7.0.0 pyyaml",
        f"""from pathlib import Path
import json, subprocess, sys
root = Path.cwd() / "merit_research"
sources = {sources!r}
for name, source in sources.items():
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(source, encoding="utf-8")""",
        f"""import gdown, tempfile
drive_id = {drive_id!r}
archive = Path.cwd() / "CS419_CIR_train.zip"
if not archive.exists() and Path("/kaggle/input").exists():
    archive = next(Path("/kaggle/input").rglob("CS419_CIR_train.zip"), archive)
if not archive.exists() and drive_id:
    archive = Path(tempfile.gettempdir()) / "CS419_CIR_train.zip"
    gdown.download(id=drive_id, output=str(archive), resume=True)
assert archive.is_file(), "Attach CS419_CIR_train.zip privately or build with --drive-id"

def run(name, *args):
    output = Path.cwd() / name
    subprocess.run([sys.executable, "-u", str(root / "scripts/train_merit_lora.py"),
                    "--archive", str(archive), "--output", str(output), *args], check=True)
    return json.loads((output / "run.json").read_text())

smoke = run("merit_smoke", "--smoke")
print(smoke["audit"], smoke["baseline"], smoke["adapted"])""",
        """full = run("merit_full")
print(full["baseline"], full["adapted"])""",
    ]
    return {
        "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": [
            "# MERIT · Pairwise LoRA\n",
            "Private research only. Use a fresh BF16 GPU runtime with Internet. Keep the ZIP and notebook private. "
            "Run the smoke test before the last cell. Save merit_full/adapter, run.json and split.json."
        ]}] + [{"cell_type": "code", "metadata": {}, "source": cell.splitlines(keepends=True),
                 "execution_count": None, "outputs": []} for cell in cells],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-id", help="Optional private Drive file ID embedded only in the generated notebook")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/merit_lora.ipynb")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook(args.drive_id), indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
