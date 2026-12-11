"""Build independent full-CIRR and source uploads; teacher weights are provisioned separately."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data.schemas import DatasetSplitGuard


def file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def train_files(root: Path) -> list[tuple[Path, str]]:
    """Validate the train mapping before packaging the full official CIRR dataset."""
    DatasetSplitGuard.assert_trainable("CIRR train offline packaging", root)
    root = root.resolve()
    split = root / "image_splits/split.rc2.train.json"
    mapping = json.loads(split.read_text(encoding="utf-8"))
    DatasetSplitGuard.assert_no_eval_overlap("CIRR offline packaging", mapping.keys())
    files = [(root / "captions/cap.rc2.train.json", "captions/cap.rc2.train.json"),
             (split, "image_splits/split.rc2.train.json")]
    for relative in sorted(set(mapping.values())):
        path = (root / relative).resolve()
        name = path.relative_to(root).as_posix()
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append((path, name))
    for name in ("LICENSE", "README.md"):
        if (root / name).is_file():
            files.append((root / name, name))
    return files


def dataset_files(root: Path) -> tuple[list[tuple[Path, str]], dict[str, Any]]:
    """Package the three official available splits without using val/test as training data."""
    # Reuse both training guards before inspecting the CIRR root/train mapping.
    selected = {name: path for path, name in train_files(root)}
    root = root.resolve()
    splits = {}
    for split in ("train", "val", "test1"):
        mapping_file = root / "image_splits" / f"split.rc2.{split}.json"
        caption_file = root / "captions" / f"cap.rc2.{split}.json"
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        annotations = json.loads(caption_file.read_text(encoding="utf-8"))
        for path in (mapping_file, caption_file):
            selected[path.relative_to(root).as_posix()] = path
        for relative in mapping.values():
            path = (root / relative).resolve()
            name = path.relative_to(root).as_posix()
            if not path.is_file():
                raise FileNotFoundError(path)
            selected[name] = path
        splits[split] = {"images": len(mapping), "queries": len(annotations),
                         "has_target_labels": any("target_hard" in row for row in annotations),
                         "purpose": "training" if split == "train" else "evaluation_only"}
    for path in sorted((root / "captions_ext").glob("cap.ext.rc2.*.json")):
        if path.name in {f"cap.ext.rc2.{split}.json" for split in splits}:
            selected[path.relative_to(root).as_posix()] = path
    for name in ("dataset_verification.json",):
        if (root / name).is_file():
            selected[name] = root / name
    return [(path, "CIRR/" + name) for name, path in sorted(selected.items())], splits


def code_files() -> list[tuple[Path, str]]:
    """Explicit source allowlist; no weights, data, credentials or local environments."""
    files = []
    for folder, pattern in (("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml"),
                            ("kaggle", "*.py"), ("kaggle", "*.ipynb"), ("tests", "*.py"),
                            ("pipeline_lab", "*.py"), ("pipeline_lab", "*.yaml")):
        files.extend(p for p in (ROOT / folder).rglob(pattern) if "__pycache__" not in p.parts)
    files += [ROOT / "README.md", ROOT / "requirements.txt", ROOT / "kaggle/teacher-requirements.txt",
              ROOT / "kaggle/retrieval-extra-requirements.txt",
              ROOT / "kaggle/vllm-requirements.txt",
              ROOT / "kaggle/shared/ensemble-extra-requirements.txt",
              ROOT / "kaggle/README.md",
              ROOT / "kaggle/rtx6000_offline/README.md",
              ROOT / "kaggle/t4x2_online/README.md",
              ROOT / "docs/kaggle-ensemble.md",
              ROOT / "docs/kaggle-native-residual.md",
              ROOT / "docs/kaggle-next-runs.md",
              ROOT / "docs/decisions/0021-next-depth-and-residual-rerank.md",
              ROOT / "docs/decisions/0019-t4-native-preserving-dag.md",
              ROOT / "docs/decisions/0020-shared-candidate-pool-ablation.md",
              ROOT / "docs/research/2026-12-11-new-ideas-review.md",
              ROOT / "docs/workspace-layout.md",
              ROOT / "configs/audits/cirr_train_group_audit_v1.json",
              ROOT / "docs/teacher-group-audit.md",
              ROOT / "docs/student-teacher-ablation.md",
              ROOT / "docs/kaggle-full-val.md",
              ROOT / "docs/kaggle-vllm.md",
              ROOT / "docs/research/vllm-compatibility-2026-12-10.md",
              ROOT / "docs/decisions/0012-paired-teacher-student-validation.md",
              ROOT / "docs/offline-teacher-plan.md", ROOT / "docs/kaggle-components.md",
              ROOT / "docs/teacher-benchmark.md",
              ROOT / "docs/kaggle-teacher-runbook.md",
              ROOT / "docs/experiments/2026-12-09-generative-teacher-8b-nf4-local.md",
              ROOT / "docs/experiments/2026-12-10-qwen32b-kaggle-result-review.md",
              ROOT / "docs/experiments/2026-12-10-qwen32b-v2-kaggle-review.md",
              ROOT / "docs/experiments/2026-12-10-group-audit-preparation-batch-smoke.md",
              ROOT / "docs/decisions/0007-unrestricted-offline-teachers.md",
              ROOT / "docs/decisions/0008-pinned-generative-teacher-benchmark.md",
              ROOT / "docs/decisions/0009-teacher-protocol-agreement-and-versioned-prompts.md",
              ROOT / "docs/decisions/0010-bounded-teacher-schema-retry.md",
              ROOT / "docs/decisions/0011-image-group-audit-and-batched-teacher.md"]
    return [(p, p.relative_to(ROOT).as_posix()) for p in sorted(set(files))]


def finish_component(folder: Path, kind: str, details: dict[str, Any]) -> Path:
    files = {p.relative_to(folder).as_posix(): {"sha256": file_hash(p), "bytes": p.stat().st_size}
             for p in sorted(folder.rglob("*")) if p.is_file()}
    manifest = {"format_version": 2, "kind": kind, **details, "files": files}
    (folder / "component_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = folder.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.part")
    compression = zipfile.ZIP_DEFLATED if kind == "cirr-code" else zipfile.ZIP_STORED
    with zipfile.ZipFile(temporary, "w", compression) as stream:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                stream.write(path, path.relative_to(folder).as_posix())
    temporary.replace(archive)
    print(f"[{kind}] {archive.resolve()} ({archive.stat().st_size / 1e6:.2f} MB)", flush=True)
    return archive


def build_dataset(folder: Path, root: Path) -> Path:
    files, splits = dataset_files(root)
    for path, name in files:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return finish_component(folder, "cirr-dataset", {
        "dataset": "CIRR rc2", "splits": splits, "contains_pinpoint": False,
        "note": "Full available official CIRR: train/val/test1. No unannotated source archives or test2."})


def build_code(folder: Path) -> Path:
    for path, relative in code_files():
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return finish_component(folder, "cirr-code", {"teacher_entrypoint": "scripts/benchmark_cirr_teacher.py",
        "teacher_status": "benchmark_only", "supported_asset_format": 2, "training_data_split": "train"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("all", "data", "code"), default="all")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/kaggle_components_current"))
    args = parser.parse_args()
    if args.component in ("all", "data") and args.data_dir is None:
        parser.error("--data-dir is required when building the CIRR dataset")
    for component, name in (("data", "cirr_dataset"), ("code", "cirr_code")):
        if args.component not in ("all", component):
            continue
        folder = args.output_dir / name
        if folder.exists() or folder.with_suffix(".zip").exists():
            raise SystemExit(f"Component already exists: {folder}; choose a new --output-dir")
        folder.mkdir(parents=True)
        if component == "data":
            build_dataset(folder, args.data_dir)
        else:
            build_code(folder)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Data/source archives are independent. Teacher benchmark included; model weights are provisioned separately.")


if __name__ == "__main__":
    main()
