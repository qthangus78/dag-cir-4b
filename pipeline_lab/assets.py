"""Resolve pinned remote snapshots or verified local runtime components."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_snapshot(spec: dict[str, Any]) -> str:
    if "runtime_root" not in spec:
        from huggingface_hub import snapshot_download
        return snapshot_download(spec["id"], revision=spec["revision"])
    root = Path(spec["runtime_root"]).resolve()
    manifest = json.loads((root / "component_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != spec.get("runtime_kind", "cirr-runtime") or manifest.get("format_version") != 2:
        raise ValueError("Expected a version-2 cirr-runtime component")
    key = spec["runtime_key"]
    metadata = manifest["models"][key]
    if metadata["repo"] != spec["id"] or metadata["revision"] != spec["revision"]:
        raise ValueError(f"Wrong pinned runtime model: {key}")
    model = (root / "models" / key).resolve()
    model.relative_to(root)
    if not metadata["files"] or "model.safetensors" not in metadata["files"]:
        raise ValueError("Incomplete runtime snapshot")
    for name, expected in metadata["files"].items():
        path = (model / name).resolve()
        path.relative_to(model)
        if file_sha(path) != expected:
            raise ValueError(f"Runtime checksum mismatch: {key}/{name}")
    print(f"[snapshot] verified {spec['id']} @ {spec['revision']}", flush=True)
    return str(model)
