"""Prepare and verify pinned official Qwen teacher snapshots for offline use."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "README.md", "LICENSE*"]


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_snapshot(root: Path, profile: dict[str, Any]) -> None:
    manifest = json.loads((root / "teacher_snapshot.json").read_text(encoding="utf-8"))
    for key in ("model", "revision", "license", "architecture_parameters"):
        if manifest.get(key) != profile[key]:
            raise ValueError(f"Teacher identity mismatch: {key}")
    files = manifest["files"]
    present = {p.name for p in root.iterdir() if p.is_file() and p.name != "teacher_snapshot.json"}
    if set(files) != present:
        raise ValueError("Manifest must cover every snapshot file")
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    required = {"config.json", "tokenizer_config.json", "preprocessor_config.json",
                "model.safetensors.index.json", *index["weight_map"].values()}
    if not required <= files.keys():
        raise ValueError("Incomplete teacher snapshot manifest")
    print(f"[snapshot] checking {len(files)} file checksums in {root}", flush=True)
    for index_number, (name, expected) in enumerate(files.items(), 1):
        path = root / name
        # HF cache may use symlinks into its adjacent blobs directory. Archive names
        # must nevertheless be relative, flat filenames, never arbitrary paths.
        if Path(name).is_absolute() or Path(name).name != name or "\\" in name:
            raise ValueError("Unsafe teacher manifest filename")
        if expected["bytes"] > 128 * 1024**2:
            print(f"[snapshot] {index_number}/{len(files)}: {name} ({expected['bytes'] / 2**30:.2f} GiB)", flush=True)
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Teacher snapshot checksum mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/offline_teacher_benchmark.yaml")
    parser.add_argument("--profile", default="local_8b_nf4")
    parser.add_argument("--local-dir", type=Path)
    args = parser.parse_args()
    import yaml
    from huggingface_hub import snapshot_download
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    profile = config["profiles"][args.profile]
    if profile["model"] not in {"Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-32B-Instruct"}:
        raise ValueError("Only reviewed official teacher repositories are supported")
    print(f"[download] {profile['model']} @ {profile['revision']}", flush=True)
    root = Path(snapshot_download(profile["model"], revision=profile["revision"], local_dir=args.local_dir,
                    allow_patterns=SNAPSHOT_PATTERNS, max_workers=4))
    files = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "teacher_snapshot.json":
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {key: profile[key] for key in ("model", "revision", "license", "architecture_parameters")}
    manifest.update({"scope": "offline_data_preparation", "files": files})
    (root / "teacher_snapshot.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    verify_snapshot(root, profile)
    print(f"[verified] {root}", flush=True)
    print("Upload the complete snapshot as a separate private model Dataset; keep CIRR and code separate.", flush=True)


if __name__ == "__main__":
    main()
