"""CPU Kaggle notebook with Internet: stage WeMM-Embedding-2B, the CIRCO annotations and the COCO unlabeled2017 photos.

The photo release has 20 GB, more than a notebook may save. Every photo is stored at the size that both embedders read
anyway, so the later resize changes nothing.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import subprocess
from threading import local
import time
from zipfile import ZIP_STORED, ZipFile

import yaml

from lora_data import Row, read, save, sha

MODEL, ANNOTATIONS, PHOTOS, SUMMARY = "model", "circo_val.json", "coco_unlabeled2017.zip", "summary.json"
SMALLEST = 4096
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/wemm_v10.yaml"
OFFLINE = ROOT / "docs/experiments/2026-12-26-wemm-offline.yaml"


def comparison_settings() -> Row:
    """Add the optional Visual/CIRCO checks only for the comparison notebooks."""
    return yaml.safe_load(OFFLINE.read_bytes())["comparison"] | yaml.safe_load(CONFIG.read_bytes())


def selection_settings() -> Row:
    """Read the original LaSCo selection and teacher settings."""
    return yaml.safe_load(OFFLINE.read_bytes())["selection"]


def download(url: str, target: Path, size: int | None = None) -> Path:
    """Resume after a dropped connection. The server of COCO supports ranges."""
    for attempt in range(1, 9):
        done = subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", str(target), url]).returncode == 0
        if done and (size is None or target.stat().st_size == size):
            return target
        print(f"Attempt {attempt}: {target.name} has {target.stat().st_size if target.is_file() else 0} bytes", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {url}")


def shrink(content: bytes, max_pixels: int, quality: int) -> bytes:
    """The photo as qwen_vl_utils would pass it to either embedder, saved as JPEG."""
    from PIL import Image
    from qwen_vl_utils import fetch_image

    with Image.open(BytesIO(content)) as image:
        photo = fetch_image({"image": image.convert("RGB"), "min_pixels": SMALLEST, "max_pixels": max_pixels}, image_patch_size=16)
    stream = BytesIO()
    photo.save(stream, "JPEG", quality=quality)
    return stream.getvalue()


def pack_photos(release: Path, target: Path, max_pixels: int, quality: int, workers: int = 4) -> int:
    """Shrink every photo of the release on several threads. ZipFile checks the CRC of each one."""
    mine = local()

    def convert(name: str) -> tuple[str, bytes]:
        if not hasattr(mine, "archive"):
            mine.archive = ZipFile(release)
        return Path(name).name, shrink(mine.archive.read(name), max_pixels, quality)

    with ZipFile(release) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool, ZipFile(target, "w", ZIP_STORED) as packed:

        def results() -> Iterator[tuple[str, bytes]]:
            for start in range(0, len(names), 512):   # a bounded queue keeps the memory small
                yield from pool.map(convert, names[start:start + 512])

        for n, (name, content) in enumerate(results(), 1):
            packed.writestr(name, content)
            if n % 10_000 == 0:
                print(f"Photos: {n}/{len(names)} in {time.monotonic() - started:.0f}s", flush=True)
    return len(names)


def check_release(folder: Path, model: Row) -> None:
    """The pinned files of the release, by content."""
    for name, expected in model["sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Unexpected {name}")


def run(cfg: Row, out: Path, scratch: Path) -> None:
    from huggingface_hub import snapshot_download

    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    model, circo = cfg["embedder"], cfg["circo"]
    snapshot_download(model["name"], revision=model["revision"], local_dir=out / MODEL,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "LICENSE"])
    check_release(out / MODEL, model)
    print("WeMM staged", flush=True)
    if sha(download(circo["annotations"], out / ANNOTATIONS)) != circo["annotations_sha256"]:
        raise ValueError("Unexpected CIRCO annotations")
    release = download(circo["photos"], scratch / "unlabeled2017.zip", circo["photos_bytes"])
    count = pack_photos(release, out / PHOTOS, model["max_pixels"], circo["jpeg_quality"])
    release.unlink()
    if count != circo["gallery"]:
        raise ValueError(f"Expected {circo['gallery']} photos, found {count}")
    save(out / SUMMARY, {"model": model["name"], "revision": model["revision"], "photos": count, "queries": len(read(out / ANNOTATIONS)),
                         "photos_bytes": (out / PHOTOS).stat().st_size, "annotations_sha256": circo["annotations_sha256"],
                         "max_pixels": model["max_pixels"], "valid_for_submission": False})
    print(json.dumps(read(out / SUMMARY), indent=1), flush=True)
