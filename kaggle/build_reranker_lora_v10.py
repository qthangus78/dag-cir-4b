"""Build the private, offline V10 notebooks. Run once with --preflight to pin inputs and schedule."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
from zipfile import ZipFile
import zlib

from build_reranker_lora import (
    ENV, EXECUTE, OUTPUT, PEFT, PEFT_SHA, ROOT, SETTINGS, bootstrap, offline_install, source_bundle,
)
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from cir_notebook import DOCKER_IMAGE

sys.path.insert(0, str(ROOT))
from lora_data import Guard, read, save, sha
from lora_v10_plan import ARCHIVE, SUPPLEMENT, TRAIN, digest, images, load, settings, summarize

SLUG = "cir-reranker-lora-v10"
PINPOINT_SLUG = "cs419-pinpoint-v10-eval-1000"
OUT = OUTPUT / "v10"
PARENT = OUTPUT / "v9c/overlay.json"
TEACHER = ROOT / "outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2" / ARCHIVE
PACK = ROOT / "outputs/fashioniq_expansion_work/kaggle-final-upload/fashioniq-addition.zip"
# Mounted on Kaggle: the FashionIQ supplement, and the CORE run whose frozen shortlist V10 is compared on.
SUPPLEMENT_SLUG = "cs419-fashioniq-500-core2b-supplement"
BASELINE_SLUG = "cir-reranker-lora-core2b-ap10-resume"

# One pass over the mount. The image folders next to the training snapshot are never listed.
LOCATE = """
FOUND = {"manifest": [], "train": [], "teacher": [], "pack": [], "baseline": []}
for folder, dirs, files in os.walk(INPUT):
    here = Path(folder)
    if TRAIN in dirs:
        FOUND["train"].append(here / TRAIN)
        dirs.clear()
    if here.name == "shared_qwen_inputs" and "manifest.json" in files:
        FOUND["manifest"].append(here / "manifest.json")
    if ARCHIVE in files:
        FOUND["teacher"].append(here / ARCHIVE)
    if "fashioniq-addition.bin" in files:
        FOUND["pack"].append(here / "fashioniq-addition.bin")
    if here.parts[-2:] == ("cir_reranker_core2b-ap10", "eval") and "visual_1212_epoch_2.jsonl" in files:
        FOUND["baseline"].append(here)
if any(len(paths) != 1 for paths in FOUND.values()):
    raise ValueError(f"Expected one copy of every input: {FOUND}")
print("Inputs located", round(time.monotonic() - STARTED), "s", flush=True)
"""

# Read the weights into the page cache while pip and the data checks run.
WARM = """
weights = [str(path) for path in sorted((base / "hub").glob("models--*/snapshots/*/*.safetensors"))]
warm = subprocess.Popen(["cat", *weights], stdout=subprocess.DEVNULL)
"""

VERIFY = """
from zipfile import ZipFile
from src.data.schemas import DatasetSplitGuard
(train_dir,), (teacher,), (pack,), (baseline,) = (FOUND[name] for name in ("train", "teacher", "pack", "baseline"))
root = train_dir.parent
for name, path in (("V10", train_dir), ("V10 teacher", teacher), ("V10 FashionIQ supplement", pack)):
    DatasetSplitGuard.assert_trainable(name, path)
overlay = WORK / "overlay.json"
overlay.write_bytes(zlib.decompress(base64.b64decode(OVERLAY, validate=True)))
if digest(overlay) != SIDECAR or digest(pack) != PACK_SHA:
    raise ValueError("Unverified V10 inputs")
with ZipFile(pack) as archive:
    names = [name for name in archive.namelist() if name.startswith(SUPPLEMENT + "/")]
    if not names or any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
        raise ValueError("Invalid FashionIQ archive path")
    archive.extractall(WORK / "fashioniq", names)
supplement = WORK / "fashioniq" / SUPPLEMENT
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
"""

PINPOINT_RUN = """
sys.path.insert(0, str(deps))
sys.path.insert(0, str(CODE / "kaggle"))
from pinpoint_v10 import prepare_images, run

expected = "93a30e95df616226543327de2a3d1f6e45e7a717bc1257e5eac192789e5f8ab2"
preflight, = [p for p in INPUT.rglob("pinpoint_v9c_embedding_preflight.json") if digest(p) == expected]
prep = json.loads(preflight.read_bytes())
pixels = "16f3ec462382d1cb801e8c5d71f2b946afa2d6cf1a5a1427d72254fcc981c9b9"
manifest, = [p for p in INPUT.rglob("sample_images_manifest.json") if digest(p) == pixels]
selection, = INPUT.rglob("cir_reranker_v10/eval/selection.json")
provenance = dict(source_sha256=SOURCE_SHA, git_commit=GIT_COMMIT, git_dirty=GIT_DIRTY,
                  model_bundle_sha256=OFFLINE_SHA, embedding_preflight_sha256=expected,
                  image_manifest_sha256=digest(manifest), selection_sha256=digest(selection))
release = WORK / "pinpoint"
prepare_images(manifest, release, prep)
run(release, preflight.parent, selection.parent.parent, OUTPUT_DIR, provenance)
"""


def replace(text: str, *changes: tuple[str, str]) -> str:
    """Replace each template fragment exactly once, so a changed template fails here and not on Kaggle."""
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"Template changed: {old}")
        text = text.replace(old, new)
    return text


def token_lengths(queries: dict[str, Any], paths: dict[str, str], rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Prompt length of every pair, from the pinned processor and the real image sizes."""
    from PIL import Image
    from qwen_vl_utils.vision_process import smart_resize
    from transformers import AutoProcessor
    import yaml

    from src.data.query_normalizer import QueryNormalizer
    from src.models.reranker import CrossModalReranker

    shared = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_bytes())["reranker"]
    processor = AutoProcessor.from_pretrained(shared["model_name"], revision=shared["revision"], local_files_only=True)
    # Only the prompt template is used here, so no weights are loaded.
    template = CrossModalReranker(model_name="lightweight_local_reranker", instruction=shared["instruction"],
                                  min_pixels=shared["min_pixels"], max_pixels=shared["max_pixels"])
    normalizer = QueryNormalizer()

    def size(path: str) -> int:
        with Image.open(path) as image:
            width, height = image.size
        height, width = smart_resize(height, width, factor=32, min_pixels=shared["min_pixels"],
                                     max_pixels=shared["max_pixels"])
        return height * width // 1024

    used = sorted({p for row in rows for p in (*queries[row["query_id"]].reference_paths,
                                               *(paths[i] for i in images(row)))})
    with ThreadPoolExecutor(max_workers=16) as pool:
        sizes = dict(zip(used, pool.map(size, used), strict=True))
    result = {}
    for row in rows:
        query = queries[row["query_id"]]
        candidates = [paths[i] for i in images(row)]
        text = normalizer.normalize(query.modification_text).canonical_text
        messages = template.build_messages(list(query.reference_paths), text, candidates[0])
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = len(processor.tokenizer.encode(prompt, add_special_tokens=False))
        fixed = count - 1 - len(query.reference_paths) + sum(sizes[p] for p in query.reference_paths)
        result[row["query_id"]] = [fixed + sizes[p] for p in candidates]
    return result


def packing(rows: list[dict[str, Any]], lengths: dict[str, list[int]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Replay the training packer to check capacity and padding before using a GPU."""
    from lora_v10_train import pack

    largest = used = padded = forwards = pairs = 0
    for start in range(0, len(rows), cfg["group"]):
        flat: list[int] = []
        units = []
        for row in rows[start:start + cfg["group"]]:
            sizes, count = lengths[row["query_id"]], len(row["listwise"])
            index = list(range(len(flat), len(flat) + len(sizes)))
            flat += sizes
            units += [index[:count], *([i] for i in index[count:])]
        widths = [((max(flat[i] for i in unit) + 7) // 8 * 8, unit) for unit in units]
        largest = max(largest, *(width * len(unit) for width, unit in widths))
        for chunk in pack(widths, cfg["tokens"], cfg["max_pairs"]):
            forwards += 1
            pairs += len(chunk)
            used += sum(flat[i] for i in chunk)
            padded += (max(flat[i] for i in chunk) + 7) // 8 * 8 * len(chunk)
    return dict(largest_list_tokens=largest, forwards=forwards, pairs=pairs, tokens=used, padded_tokens=padded,
                pairs_per_forward=round(pairs / forwards, 2), longest_prompt=max(map(max, lengths.values())))


def preflight() -> None:
    cfg, parent = settings(), read(PARENT)
    train, supplement = ROOT / "data" / TRAIN, ROOT / SUPPLEMENT
    Guard.assert_trainable("LoRA V10", supplement)
    files = ("corpus_train.json", "queries_train.json", "summary.json", "teacher_top20.jsonl")
    meta = dict(config=cfg, teacher=parent["teacher"], images=parent["images"], ignore=parent["ignore"],
                aliases={old.removeprefix("data/"): new.removeprefix("data/")
                         for old, new in parent["aliases"].items()},
                manifests=dict(train=parent["splits"]["train"]["manifest_sha256"],
                               supplement={name: sha(supplement / name) for name in files}))
    with ZipFile(PACK) as archive:
        if any(hashlib.sha256(archive.read(f"{SUPPLEMENT}/{name}")).hexdigest() != expected
               for name, expected in meta["manifests"]["supplement"].items()):
            raise ValueError("The uploaded FashionIQ supplement differs from the local copy")
    queries, paths, epoch, probe = load(ROOT / "data", TEACHER, supplement, meta, cfg)
    meta["schedule"] = digest(epoch, probe)
    plan = summarize(epoch, probe)
    lengths = token_lengths(queries, paths, epoch + probe)
    report = dict(schedule=meta["schedule"], plan=plan, steps=-(-len(epoch) // cfg["group"]),
                  packing=packing(epoch, lengths, cfg), pack_sha256=sha(PACK), train=str(train.relative_to(ROOT)))
    if report["packing"]["largest_list_tokens"] > cfg["tokens"]:
        raise ValueError(f"A teacher list needs {report['packing']['largest_list_tokens']} tokens")
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "overlay.json", meta)
    save(OUT / "preflight.json", dict(report, overlay=sha(OUT / "overlay.json")))
    print(json.dumps(report, indent=2))


def cells() -> tuple[list[tuple[str, str, str]], str]:
    report, meta = read(OUT / "preflight.json"), read(OUT / "overlay.json")
    if (report["overlay"] != sha(OUT / "overlay.json") or report["schedule"] != meta["schedule"]
            or meta["config"] != settings() or report["pack_sha256"] != sha(PACK)
            or sha(PEFT) != PEFT_SHA):
        raise ValueError("Rerun --preflight")
    files = [*(ROOT / "kaggle").glob("lora_*.py"), ROOT / "configs/reranker_lora_v10.yaml"]
    bundle, fingerprint = source_bundle(tuple(files))
    env = ENV.split("offline, =")[0].replace("/working/cir_reranker", "/working/cir_reranker_v10")
    locate = f"TRAIN = {TRAIN!r}\nARCHIVE = {ARCHIVE!r}\n" + LOCATE
    # The wheel is embedded, so pip starts as soon as the mounted model bundle has been checked.
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    payload = base64.b64encode(zlib.compress((OUT / "overlay.json").read_bytes(), 9)).decode()
    verify = (f"SUPPLEMENT = {SUPPLEMENT!r}\nDATA_SHA = {meta['images']!r}\nPACK_SHA = {report['pack_sha256']!r}\n"
              f"SIDECAR = {report['overlay']!r}\nOVERLAY = {payload!r}\n" + VERIFY)
    limit = settings()["stop_minutes"] + 15
    run = replace(EXECUTE, ("__TRAIN_MODULE__", "lora_v10_train"), ("417*60", f"{limit}*60"),
                  ("native_bf16=bf16", "native_bf16=bf16, sidecar=SIDECAR, teacher_path=str(teacher), "
                                       "supplement=str(supplement), baseline=str(baseline)"))
    return [
        ("markdown", "purpose", "# V10 · Shared Qwen LoRA\nOne epoch of listwise distillation from complete "
                                "Qwen 8B top-20 lists, then one Visual 1212 validation pass."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", locate),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "inputs", verify),
        ("code", "train", run),
    ], fingerprint


def write_pinpoint() -> None:
    """Score the frozen adapter on the PinPoint sample, images and shortlist of the V9-C evaluation."""
    code = ROOT / "kaggle"
    files = [*code.glob("lora_*.py"), *(code / name for name in (
        "pinpoint_v10.py", "pinpoint_shared_qwen.py", "pinpoint_frozen_adapter.py",
    )), ROOT / "configs/reranker_lora_v10.yaml"]
    bundle, fingerprint = source_bundle(tuple(files))
    env = ENV.split("offline, =")[0].replace("/working/cir_reranker", "/working/pinpoint_v10")
    directory = OUTPUT / "run-v10-pinpoint"
    write_notebook(directory, PINPOINT_SLUG, "CS419 PinPoint V10 Eval 1000", [
        ("markdown", "purpose", "# PinPoint V10\nEvaluation of the frozen V10 adapter on the 1,000-query sample. "
                                "No training or tuning."),
        ("code", "environment", SETTINGS + env),
        ("code", "dependencies", offline_install()),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "evaluate", PINPOINT_RUN),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       dataset_sources=[f"{OWNER}/cs419-pinpoint-v9c-eval-1000-shortlist"],
       kernel_sources=[f"{OWNER}/{name}" for name in (INPUT_SLUG, SLUG, "cs419-pinpoint-v9c-sample-images")])
    verify_notebook(directory, PINPOINT_SLUG, fingerprint)


def verify_notebook(directory: Path, slug: str, fingerprint: str, owner: str = OWNER) -> None:
    info = read(directory / "kernel-metadata.json")
    path = directory / info["code_file"]
    if (info["id"] != f"{owner}/{slug}" or info["machine_shape"] != "NvidiaRtxPro6000" or not info["is_private"]
            or info["enable_internet"] or path.stat().st_size >= 1_000_000):
        raise ValueError("Unexpected notebook settings")
    print(json.dumps(info, indent=2), fingerprint, sha(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="rebuild the overlay and check it locally")
    mode.add_argument("--pinpoint", action="store_true", help="build the PinPoint evaluation of the frozen adapter")
    options = parser.parse_args()
    if options.pinpoint:
        write_pinpoint()
        return
    if options.preflight:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        preflight()
        return
    content, fingerprint = cells()
    directory = OUTPUT / "run-v10"
    write_notebook(directory, SLUG, "CIR Reranker LoRA V10", content, enable_gpu=True, enable_internet=False,
                   machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
                   dataset_sources=[f"{OWNER}/cs419-cir-train-val-v4", f"{OWNER}/cir-v8-teacher-s1-rerank8b-9601",
                                    f"{OWNER}/{SUPPLEMENT_SLUG}"],
                   kernel_sources=[f"{OWNER}/{INPUT_SLUG}", f"{OWNER}/{BASELINE_SLUG}"],
                   competition_sources=["generalist-gaming-agent"])
    verify_notebook(directory, SLUG, fingerprint)


if __name__ == "__main__":
    main()
