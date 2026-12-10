"""Resolve independently versioned Kaggle code/data/runtime components without network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import zipfile
from typing import Any


def file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    """Validate every member before writing any of the archive."""
    with zipfile.ZipFile(archive) as stream:
        for info in stream.infolist():
            (destination / info.filename).resolve().relative_to(destination.resolve())
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Component archives may not contain symlinks")
        destination.mkdir(parents=True, exist_ok=True)
        entries = stream.infolist()
        print(f"[extract] {archive.name}: {len(entries):,} entries -> {destination}", flush=True)
        last_update = time.monotonic()
        for index, info in enumerate(entries, 1):
            if info.file_size >= 128 * 1024**2:
                print(f"[extract] large file: {info.filename} ({info.file_size / 2**30:.2f} GiB)", flush=True)
            stream.extract(info, destination)
            if time.monotonic() - last_update >= 5 or index == len(entries):
                print(f"[extract] {archive.name}: {index:,}/{len(entries):,} entries", flush=True)
                last_update = time.monotonic()


def read_manifest(root: Path, kind: str) -> dict[str, Any]:
    manifest = json.loads((root / "component_manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("format_version") != 2 or manifest.get("kind") != kind:
        raise ValueError(f"Wrong component kind/version in {root}")
    return manifest


def verify_component(root: Path, kind: str) -> dict[str, Any]:
    manifest = read_manifest(root, kind)
    total = len(manifest["files"])
    print(f"[verify] {kind}: checking SHA256 of {total:,} files in {root}", flush=True)
    started = last_update = time.monotonic()
    verified_bytes = 0
    for index, (relative, info) in enumerate(manifest["files"].items(), 1):
        path = (root / relative).resolve()
        path.relative_to(root.resolve())
        if info["bytes"] >= 128 * 1024**2:
            print(f"[verify] large file: {relative} ({info['bytes'] / 2**30:.2f} GiB)", flush=True)
        if path.stat().st_size != info["bytes"] or file_hash(path) != info["sha256"]:
            raise ValueError(f"Corrupt {kind} file: {relative}")
        verified_bytes += info["bytes"]
        if time.monotonic() - last_update >= 5 or index == total:
            print(f"[verify] {kind}: {index:,}/{total:,} files, {verified_bytes / 2**30:.2f} GiB, "
                  f"{time.monotonic() - started:.1f}s", flush=True)
            last_update = time.monotonic()
    return manifest


def component_roots(inputs: Path, kind: str) -> list[Path]:
    """Probe mount roots only; never walk competition/gallery/model payload trees."""
    roots = {inputs}
    for child in inputs.iterdir():
        if child.is_dir() and child.name not in {"datasets", "competitions", "models"}:
            roots.add(child)
    # Modern Kaggle mounts: /kaggle/input/datasets/<owner>/<slug>[/versions/<n>].
    namespace = inputs / "datasets"
    if namespace.is_dir():
        for owner in namespace.iterdir():
            if owner.is_dir():
                roots.add(owner)
                roots.update(path for path in owner.iterdir() if path.is_dir())
    expanded = set(roots)
    for root in roots:
        versions = root / "versions"
        if versions.is_dir():
            expanded.update(path for path in versions.iterdir() if path.is_dir())
    # Handle one archive wrapper directory with a known component name without a glob.
    for root in list(expanded):
        expanded.update(root / name for name in (kind, kind.replace("-", "_")))
    return sorted(expanded)


def locate_component(inputs: Path, work: Path, kind: str) -> Path:
    """Accept direct mounts/ZIPs without recursively scanning all Kaggle inputs."""
    print(f"[find] {kind}: probing mount roots under {inputs}", flush=True)
    direct = []
    archives = []
    manifests = []
    seen = set()
    for root in component_roots(inputs, kind):
        path = root / "component_manifest.json"
        if path.is_file() and path.resolve() not in seen:
            manifest = json.loads(path.read_text(encoding="utf-8-sig"))
            if manifest.get("kind") == kind:
                seen.add(path.resolve())
                direct.append(root)
                manifests.append(manifest)
        archive = root / (kind.replace("-", "_") + ".zip")
        if archive.is_file() and archive.resolve() not in seen:
            with zipfile.ZipFile(archive) as stream:
                manifest = json.loads(stream.read("component_manifest.json"))
            if manifest.get("kind") != kind or manifest.get("format_version") != 2:
                raise ValueError(f"Wrong ZIP component: {archive}")
            seen.add(archive.resolve())
            archives.append(archive)
            manifests.append(manifest)
    signatures = {json.dumps(manifest, sort_keys=True) for manifest in manifests}
    if len(signatures) != 1:
        raise ValueError(f"Attach exactly one {kind} Dataset; found roots={direct}, archives={archives}")
    if direct:
        print(f"[find] {kind}: {direct[0]}", flush=True)
        return direct[0]
    with zipfile.ZipFile(archives[0]) as stream:
        manifest = json.loads(stream.read("component_manifest.json"))
    # Key extraction by manifest so changing code does not duplicate large runtime/data.
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    destination = work / "assets" / kind / key
    marker = destination / ".extraction_complete"
    if not marker.exists():
        safe_extract(archives[0], destination)
        marker.write_text(key, encoding="utf-8")
    print(f"[find] {kind}: {destination}", flush=True)
    return destination
