"""Build the two private notebooks that pick LaSCo train queries with WeMM. See wemm_lasco.py.

    python kaggle/build_wemm_lasco.py

A CPU notebook with Internet stages COCO train2014 and the LaSCo sentences. The GPU notebook runs offline on that output, the
staged WeMM model and the private train photos of the account. The script only writes local files. It uploads nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_reranker_lora_v10 import SUPPLEMENT_SLUG
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, MODELS, OWNER, PACKAGES, SETUP, write_notebook
from build_shared_qwen_notebook import bootstrap, source_bundle
from build_wemm_trial import INPUTS as MODEL_SLUG, PHOTO_DATASET
from cir_notebook import DOCKER_IMAGE
from lora_data import read
from lora_v10_plan import TRAIN
from wemm_data import CONFIG, OFFLINE
from wemm_lasco import PREFIX, SUMMARY

WORK, VALIDATION = ROOT / "outputs/wemm_lasco", ROOT / "data/cir/val"
CONFIGS = (CONFIG, OFFLINE)
INPUTS, RUN = "cs419-lasco-inputs", "cs419-wemm-lasco"
ARCHIVE, DATASET = "embed_lora_input.bin", "cs419-embed-lora-input"

DOWNLOAD = """
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
WORK = Path("/kaggle/temp/lasco")
WORK.mkdir(parents=True, exist_ok=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyYAML"])
"""
STAGE = """
sys.path.insert(0, str(CODE / "kaggle"))
from wemm_data import selection_settings
from wemm_lasco import stage
print(shutil.disk_usage("/kaggle/working"), flush=True)
stage(selection_settings(), BANNED, Path("/kaggle/working/lasco_inputs"))
"""
SELECT = """
import time
STARTED = time.monotonic()
import yaml
sys.path.insert(0, str(CODE / "kaggle"))
found = {name: [] for name in ("base", "round1", "supplement", "pack", "lasco", "model")}
files_of = {"embed_teacher_input.bin": "round1", "fashioniq-addition.bin": "supplement", ARCHIVE: "pack"}
for folder, dirs, files in os.walk(INPUT):
    here = Path(folder)
    if TRAIN in dirs:
        found["base"].append(here)
        dirs.clear()
    for name in files_of.keys() & set(files):
        found[files_of[name]].append(here / name)
    if SUMMARY in files:
        found["lasco"].append(here)
        dirs.clear()
    if here.name == "model" and here.parent.name == "wemm_inputs":
        found["model"].append(here)
if any(len(paths) != 1 for paths in found.values()):
    raise ValueError(f"Expected one copy of every input: {found}")
folders = {name: paths[0] for name, paths in found.items()}
from wemm_data import CONFIG, selection_settings
from wemm_lasco import run
embedder = yaml.safe_load(CONFIG.read_bytes())["embedder"]
report = run(folders, PACK_SHA, folders["model"], embedder, selection_settings(), WORK / "run",
             Path("/kaggle/working/wemm_lasco"), STARTED, {"source_sha256": SOURCE_SHA, "git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY})
if not report["complete"]:
    raise RuntimeError("Too few queries or photos, see run.json")
"""


def validation_photos(folder: Path = VALIDATION) -> list[int]:
    """COCO numbers of every photo in the validation set. They stay out of the train queries and the train gallery."""
    ids = {c["image_id"] for c in read(folder / "corpus_val.json")}
    ids |= {i for q in read(folder / "queries_val.json") for i in (*q["reference_ids"], *q["positive_ids"])}
    return sorted(int(i.removeprefix(PREFIX)) for i in ids if i.startswith(PREFIX))


def build(work: Path = WORK) -> dict[str, object]:
    code = ROOT / "kaggle"
    banned = validation_photos()
    bundle, fingerprint = source_bundle((*CONFIGS, *(code / f"{n}.py" for n in ("wemm_lasco", "wemm_data", "lora_data"))))
    write_notebook(work / "inputs", INPUTS, "CS419 LaSCo Inputs", [
        ("markdown", "purpose", "# LaSCo train queries and COCO train2014\nPublic train data, academic use only."),
        ("code", "setup", DOWNLOAD), ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "stage", f"BANNED = {banned!r}\n" + STAGE),
    ], enable_internet=True)

    names = ("wemm_lasco", "wemm_trial", "wemm_data", "vocab_prune", "embed_lora", "embed_lora_plan", "embed_teacher_round2", "lora_data",
             "lora_v10_plan", "cir_s1_mining", "cir_labels_core")
    bundle, fingerprint = source_bundle((*CONFIGS, *(code / f"{name}.py" for name in names)))
    pack_sha = read(ROOT / "outputs/embed_lora/expected.json")["archive_sha256"]
    write_notebook(work / "run", RUN, "CS419 WeMM LaSCo", [
        ("markdown", "purpose", "# WeMM picks LaSCo train queries and hard photos\nTrain data only. Trains nothing, never opens PinPoint."),
        ("code", "settings", f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\nTRAIN = {TRAIN!r}\nARCHIVE = {ARCHIVE!r}\n"
                             f"PACK_SHA = {pack_sha!r}\nSUMMARY = {SUMMARY!r}\n"),
        ("code", "setup", SETUP), ("code", "source", bootstrap(bundle, fingerprint)), ("code", "select", SELECT),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       dataset_sources=[f"{OWNER}/{slug}" for slug in (DATASET, PHOTO_DATASET, "cs419-embed-teacher-input", SUPPLEMENT_SLUG)],
       kernel_sources=[f"{OWNER}/{slug}" for slug in (INPUT_SLUG, MODEL_SLUG, INPUTS)])
    sizes = {p.name: round(p.stat().st_size / 1e3) for p in work.glob("*/*.ipynb")}
    if max(sizes.values()) >= 1000:
        raise ValueError(f"A notebook is too large for Kaggle: {sizes}")
    return {"source_sha256": fingerprint, "kilobytes": sizes, "validation_photos": len(banned)}


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
