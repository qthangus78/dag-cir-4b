"""Run blind multi-reference judgments for one private external CIR shard."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
import time
from zipfile import ZipFile

from cir_candidate_generation import TransformersGenerator
from cir_candidate_runtime import audited_model, resize_image
from cir_candidate_top8 import direct_result
from cir_labels_core import digest, file_hash, write_json, write_rows
from cir_labels_runtime import INPUT, cuda_info, find_qwen, validate_weights
from external_judge_input import direct_request

FLAGS = {"train_eligible": False, "valid_for_submission": False, "fallback_mode": False}


def image_reader(root: Path, hashes: dict[str, str]):
    from PIL import Image, ImageOps

    archives = list(root.rglob("review_images.zip"))
    if archives:
        path, = archives
        archive = ZipFile(path)
    else:
        archive = None
        first, = root.rglob(next(iter(hashes.values())) + ".img")
        folder = first.parent

    @lru_cache(maxsize=128)
    def read(iid: str) -> Image.Image:
        name = hashes[iid] + ".img"
        blob = archive.read(name) if archive else (folder / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != hashes[iid]:
            raise ValueError(f"Image checksum mismatch for {iid}")
        with Image.open(BytesIO(blob)) as image:
            return resize_image(ImageOps.exif_transpose(image).convert("RGB"), 672)

    return read


def run(config: dict) -> None:
    import torch
    import transformers

    start = time.monotonic()
    gpu = cuda_info()
    snapshot = find_qwen("32b")
    validate_weights(snapshot, "qwen3_vl")
    pairs = config["pairs"]
    if any(config.get(k) is not v for k, v in FLAGS.items()) or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("Invalid review shard")
    load = image_reader(INPUT, config["hashes"])
    before = time.monotonic()
    generator = TransformersGenerator(snapshot, config)
    load_sec = time.monotonic() - before
    audit = generator.inspect_model(lambda model: audited_model(config["qwen"], model, "offline_candidate_judge"))
    results = []
    path = Path("/kaggle/working/judgments.jsonl")
    requests = (direct_request(pair, load) for pair in pairs)
    for pair, (pid, output) in zip(pairs, generator.generate(requests, focused=False), strict=True):
        result = direct_result(output)
        if pair["pair_id"] != pid or result["error"]:
            raise ValueError(f"Invalid result for {pid}")
        results.append({**pair, **result, "seconds": output.elapsed_seconds / output.batch_size})
        if len(results) % 100 == 0:
            write_rows(path, results)
            print(f"Judged {len(results)}/{len(pairs)} in {time.monotonic() - start:.1f}s", flush=True)
    write_rows(path, results)
    report = dict(**FLAGS, run_id=digest(config), count=len(results), labels=Counter(r["visual_label"] for r in results),
                  gpu=gpu, audit=audit, load_sec=load_sec, wall_sec=time.monotonic() - start,
                  transformers=transformers.__version__, peak_bytes=torch.cuda.max_memory_allocated(),
                  sha256=file_hash(path))
    write_json(path.with_name("review_manifest.json"), report)
    print(report, flush=True)
