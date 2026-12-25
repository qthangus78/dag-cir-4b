"""Build the notebook of the image-side LoRA, which continues from the output of cs419-embed-query-lora.

    python kaggle/build_embed_lora_image.py

It uses the uploaded packs of build_embed_lora.py, so do not rebuild those between the two runs. Uploads nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import build_embed_lora as first
from build_reranker_lora import ENV, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import SLUG as V10_SLUG, SUPPLEMENT_SLUG, WARM, replace
from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from cir_notebook import DOCKER_IMAGE
from embed_lora import PIPELINE
from embed_lora_pinpoint import SAMPLE
from lora_data import read, sha
from lora_v10_plan import TRAIN

KERNEL = "cs419-embed-image-lora"
FILES = ("embed_lora.py", "embed_lora_image.py", "embed_lora_image_pinpoint.py", "embed_lora_pinpoint.py", "embed_lora_plan.py",
         "lora_data.py", "lora_v10_plan.py", "lora_vision.py")

LOCATE = replace(
    first.LOCATE,
    ('"sample", "mirror")}', '"sample", "mirror", "first")}'),
    ("    for name in FILES.keys() & set(files):", '    if here.name == "embed_lora" and "summary.json" in files:\n        FOUND["first"].append(here)\n'
                                                   "    for name in FILES.keys() & set(files):"))
RUN = replace(
    first.RUN,
    ("folders = {name: str(FOUND[name][0]) for name in TRAIN_INPUTS}",
     "query = FOUND[\"first\"][0]\n"
     "folders = {name: str(FOUND[name][0]) for name in TRAIN_INPUTS} | {\n"
     "    \"query_summary\": str(query / \"summary.json\"), \"query_adapter\": str(query / \"chosen\"),\n"
     "    \"query_scores\": str(query / \"p_yes_new.jsonl\"), \"query_vectors\": str(query / \"vectors\")}"),
    ("from embed_lora import run", "from embed_lora_image import run"))
MEASURE = replace(
    first.MEASURE,
    ('for name in ("v10", "sample", "mirror")}', 'for name in ("v10", "sample", "mirror")} | {"query_pinpoint": str(query / "pinpoint"), "query_adapter": str(query / "chosen")}'),
    ("from embed_lora_pinpoint import run", "from embed_lora_image_pinpoint import run"))


def notebook() -> Path:
    pack, sample = first.WORK / "dataset" / first.ARCHIVE, first.WORK / "pinpoint" / SAMPLE
    if sha(pack) != read(first.WORK / "expected.json")["archive_sha256"]:
        raise ValueError("Unexpected train pack")
    configs = [ROOT / "configs" / name for name in ("embed_lora.yaml", "embed_lora_image.yaml", PIPELINE)]
    bundle, fingerprint = source_bundle((*(ROOT / "kaggle" / name for name in FILES), *configs))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", "/working/embed_lora_image"))
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    folder = first.WORK / "image_notebook"
    write_notebook(folder, KERNEL, "CS419 Embed Image LoRA", [
        ("markdown", "purpose", "# Image-side LoRA for the Stage 1 embedder\nTrains on public CIR train data only, against the locked query LoRA. "
                                "Checkpoints are chosen on the 1,212 validation queries. The locked choice, with the query LoRA alone as its control, "
                                "is then measured once on 1,000 PinPoint queries. That result never changes the choice."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nARCHIVE = {first.ARCHIVE!r}\nPACK_SHA = {sha(pack)!r}\n"
                           f"SAMPLE = {SAMPLE!r}\nSAMPLE_SHA = {sha(sample)!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "train", RUN),
        ("code", "pinpoint", MEASURE),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       dataset_sources=[f"{OWNER}/{slug}" for slug in (first.DATASET, first.PINPOINT_DATASET, "cs419-cir-train-val-v4", "cs419-embed-teacher-input", SUPPLEMENT_SLUG)],
       kernel_sources=[f"{OWNER}/{slug}" for slug in (INPUT_SLUG, V10_SLUG, GALLERY_SLUG, first.KERNEL)])
    path = folder / f"{KERNEL}.ipynb"
    if path.stat().st_size >= 1_000_000:
        raise ValueError("The notebook is too large for Kaggle")
    return path


if __name__ == "__main__":
    path = notebook()
    print(json.dumps({"notebook": str(path.relative_to(ROOT)), "kilobytes": round(path.stat().st_size / 1e3)}))
