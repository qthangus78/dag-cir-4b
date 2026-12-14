"""Mirror the PinPoint release and its images into Kaggle notebook output.

Runs in a CPU Kaggle notebook with Internet on (see kaggle/build_pinpoint_shared_qwen.py).
Downloads the release files at a pinned commit, then every corpus and reference
image from the Pinterest CDN, and stores them in 16 uncompressed ZIP shards keyed
by the first hex digit of the signature. Output layout, under OUT:

    pinpoint/<release files>            parquet, index_signatures.txt, licenses, evaluate.py
    images/images_<0-f>.zip             <signature>.jpg entries, ZIP_STORED
    pinpoint_gallery_manifest.json      commit, counts, shard sha256, failures

PinPoint is evaluation-only (DR-02): this script only copies files. It never
reads labels beyond what is needed to list the reference images to download.
Data is CC BY 4.0, images CC BY 2.0 per the release; keep the output private and
keep image_attribution.json next to the images.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable
import urllib.error
import urllib.request
import zipfile

PINPOINT_REPO = "pinterest/pinpoint-dataset"
PINPOINT_COMMIT = "059d6e4ae191d3f0775cbe2e9cf77baa0e714126"
RELEASE_FILES = (
    "pinpoint_licensed.parquet", "index_signatures.txt", "image_attribution.json",
    "DATA_LICENSE.TXT", "CODE_LICENSE.TXT", "README.md",
)  # evaluate.py is left out on purpose: scoring goes through scripts/score_pinpoint.py
EVAL_ONLY_MARKER = ".cs419_eval_only"  # same name as DatasetSplitGuard.EVAL_ONLY_MARKER
MARKER_TEXT = ("CS419: evaluation-only dataset (PinPoint private test). "
               "Training or fine-tuning on this data is prohibited.\n")
CORPUS_COUNT = 109_600  # release file at PINPOINT_COMMIT (README says 109,599, slides 109,601)
QUERY_COUNT = 7_635
MANIFEST = "pinpoint_gallery_manifest.json"
SHARDS = "0123456789abcdef"
SIGNATURE = re.compile(r"^[0-9a-f]{32}$")
MISSING = frozenset({"", "none", "nan", "null"})
USER_AGENT = "Mozilla/5.0 (compatible; research-dataset-mirror)"


def image_url(signature: str) -> str:
    """Pinterest CDN URL from the release README (same as src.data.pinpoint_dataset)."""
    s = signature
    return f"https://i.pinimg.com/736x/{s[:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg"


def shard_name(signature: str) -> str:
    return f"images_{signature[0]}.zip"


def _valid(signature: str) -> str:
    if not SIGNATURE.fullmatch(signature):
        raise ValueError(f"Invalid PinPoint image signature {signature!r}")
    return signature


def required_signatures(index_lines: Iterable[str], reference_cells: Iterable[Any]) -> tuple[list[str], list[str]]:
    """(corpus signatures in release order, references missing from the corpus)."""
    corpus = [_valid(line.strip()) for line in index_lines if line.strip()]
    if len(set(corpus)) != len(corpus):
        raise ValueError("index_signatures.txt lists a signature twice")
    known = set(corpus)
    extra: set[str] = set()
    for cell in reference_cells:
        text = "" if cell is None else str(cell).strip()
        if text.lower() in MISSING:
            continue
        if _valid(text) not in known:
            extra.add(text)
    return corpus, sorted(extra)


def is_jpeg_like(data: bytes) -> bool:
    """Cheap format check: JPEG, PNG, GIF or WebP magic bytes."""
    return (
        data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"
        or data[:6] in (b"GIF87a", b"GIF89a") or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_image(signature: str, get: Callable[[str], bytes] = _http_get, retries: int = 4,
                sleep: Callable[[float], None] = time.sleep) -> bytes:
    """Image bytes, retrying transient errors with backoff. 404 fails at once."""
    error: Exception | None = None
    for attempt in range(retries):
        try:
            data = get(image_url(signature))
            if len(data) < 100 or not is_jpeg_like(data):
                raise ValueError(f"not an image ({len(data)} bytes)")
            return data
        except urllib.error.HTTPError as exc:
            error = exc
            if exc.code in (403, 404, 410):
                break
        except (OSError, ValueError) as exc:
            error = exc
        sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"{signature}: {error}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_release(out: Path, get: Callable[[str], bytes] = _http_get) -> dict[str, str]:
    folder = out / "pinpoint"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in RELEASE_FILES:
        data = get(f"https://raw.githubusercontent.com/{PINPOINT_REPO}/{PINPOINT_COMMIT}/{name}")
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
        print(f"Release file {name}: {len(data):,} bytes", flush=True)
    return hashes


def reference_cells(parquet: Path) -> list[Any]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["query_id", "query_image_signature", "query_image_signature2"])
    if table.num_rows != QUERY_COUNT:
        raise ValueError(f"Expected {QUERY_COUNT:,} PinPoint queries, found {table.num_rows:,}")
    return table.column("query_image_signature").to_pylist() + table.column("query_image_signature2").to_pylist()


def mirror_images(signatures: list[str], out: Path, workers: int = 32,
                  fetch: Callable[[str], bytes] = fetch_image) -> dict[str, Any]:
    folder = out / "images"
    folder.mkdir(parents=True, exist_ok=True)
    archives = {s: zipfile.ZipFile(folder / f"images_{s}.zip", "w", zipfile.ZIP_STORED) for s in SHARDS}
    failures: dict[str, str] = {}
    total_bytes = 0
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch, signature): signature for signature in signatures}
            for done, future in enumerate(as_completed(futures), 1):
                signature = futures[future]
                try:
                    data = future.result()
                except Exception as exc:  # recorded per image; the run fails on too many
                    failures[signature] = str(exc)[:300]
                else:
                    # Results are consumed on this thread only, so the archives need no lock.
                    archives[signature[0]].writestr(f"{signature}.jpg", data)
                    total_bytes += len(data)
                if done % 5000 == 0 or done == len(signatures):
                    rate = done / (time.perf_counter() - started)
                    print(f"Images {done:,}/{len(signatures):,} · {rate:.0f}/s · failed {len(failures):,} · "
                          f"{total_bytes / 2**30:.2f} GiB", flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    shards = {}
    for s in SHARDS:
        path = folder / f"images_{s}.zip"
        with zipfile.ZipFile(path) as archive:
            count = len(archive.namelist())
        shards[path.name] = {"images": count, "bytes": path.stat().st_size, "sha256": _sha256(path)}
    return {"failures": failures, "image_bytes": total_bytes, "shards": shards,
            "seconds": round(time.perf_counter() - started, 1)}


def mark_eval_only(*folders: Path) -> None:
    """Drop the DR-02 marker so DatasetSplitGuard refuses these folders for training."""
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / EVAL_ONLY_MARKER).write_text(MARKER_TEXT, encoding="utf-8")


def build(out: Path, workers: int = 32, max_failure_ratio: float = 0.002) -> dict[str, Any]:
    mark_eval_only(out, out / "pinpoint", out / "images")
    release = download_release(out)
    folder = out / "pinpoint"
    lines = (folder / "index_signatures.txt").read_text(encoding="utf-8").splitlines()
    corpus, extra = required_signatures(lines, reference_cells(folder / "pinpoint_licensed.parquet"))
    if len(corpus) != CORPUS_COUNT:
        raise ValueError(f"Expected {CORPUS_COUNT:,} corpus images, found {len(corpus):,}")
    signatures = corpus + extra
    print(f"PinPoint {len(corpus):,} corpus images + {len(extra)} reference-only images", flush=True)
    images = mirror_images(signatures, out, workers=workers)
    manifest = {
        "repo": PINPOINT_REPO, "commit": PINPOINT_COMMIT, "release_sha256": release,
        "corpus_images": len(corpus), "reference_only_images": extra,
        "queries": QUERY_COUNT, "downloaded": len(signatures) - len(images["failures"]),
        **images, "license": "data CC BY 4.0, images CC BY 2.0 (see pinpoint/image_attribution.json)",
        "purpose": "PinPoint evaluation-only mirror (DR-02: never train or tune on it)",
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ratio = len(images["failures"]) / len(signatures)
    if ratio > max_failure_ratio:
        raise RuntimeError(f"{len(images['failures']):,} images failed ({ratio:.2%}); re-run the notebook.")
    print(f"Done: {manifest['downloaded']:,} images, {images['image_bytes'] / 2**30:.2f} GiB, "
          f"{len(images['failures'])} failures", flush=True)
    return manifest


def extract_gallery(mirror: Path, root: Path) -> dict[str, Any]:
    """Unpack a mirror into a PinPointEvalDataset root (release files + images/<sig>.jpg).

    Verifies every shard against the manifest first. Idempotent: an already
    complete root is reused."""
    manifest = json.loads((mirror / MANIFEST).read_text(encoding="utf-8"))
    if manifest["commit"] != PINPOINT_COMMIT:
        raise ValueError(f"Mirror was built from PinPoint {manifest['commit']}, expected {PINPOINT_COMMIT}")
    images = root / "images"
    done = root / ".extracted.json"
    if done.is_file() and json.loads(done.read_text(encoding="utf-8")) == manifest["shards"]:
        return manifest
    mark_eval_only(root, images)
    for name in RELEASE_FILES:
        (root / name).write_bytes((mirror / "pinpoint" / name).read_bytes())
    for name, entry in sorted(manifest["shards"].items()):
        path = mirror / "images" / name
        if path.stat().st_size != entry["bytes"] or _sha256(path) != entry["sha256"]:
            raise ValueError(f"Shard {name} differs from the gallery manifest")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(images)
    done.write_text(json.dumps(manifest["shards"]), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    build(Path("/kaggle/working/pinpoint_gallery"))
