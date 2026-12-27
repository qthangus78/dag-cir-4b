"""Build the two private notebooks of the WeMM-Embedding-2B trial. See wemm_trial.py.

    python kaggle/build_wemm_trial.py

A CPU notebook with Internet stages the public model and the CIRCO photos. The GPU notebook runs offline on its output
and on private inputs that the account already holds. The script only writes local files. It uploads nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_embed_lora import KERNEL as SCORES_SLUG
from build_reranker_lora import ENV, PEFT, PEFT_SHA, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import SLUG as V10_SLUG, WARM, replace
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from cir_notebook import DOCKER_IMAGE
from lora_data import sha
from lora_v10_plan import TRAIN
from wemm_data import CONFIG, OFFLINE
from wemm_trial import PIPELINE

WORK = ROOT / "outputs/wemm_trial"
INPUTS, RUN, PHOTO_DATASET = "cs419-wemm-inputs", "cs419-wemm-trial", "cs419-cir-train-val-v4"
SCORES, SCORES_SHA = "p_yes_new.jsonl", "0a370274b768d834b47a28d729550cc79112e6d7c82f59927a2433f6ba470dd2"

SETUP = """
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
WORK = Path("/kaggle/temp/wemm")
WORK.mkdir(parents=True, exist_ok=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "qwen-vl-utils==0.0.14", "PyYAML"])
"""
PREPARE = """
sys.path.insert(0, str(CODE / "kaggle"))
from wemm_data import comparison_settings, run
print(shutil.disk_usage("/kaggle/working"), shutil.disk_usage(WORK), flush=True)
run(comparison_settings(), Path("/kaggle/working/wemm_inputs"), WORK / "download")
"""
LOCATE = """
FOUND = {name: [] for name in ("manifest", "base", "v10", "wemm")}
scores = None
for folder, dirs, files in os.walk(INPUT):
    here = Path(folder)
    dirs[:] = [d for d in dirs if "pinpoint" not in d.lower()]   # results of an earlier notebook, not for this trial
    if TRAIN in dirs:
        FOUND["base"].append(here)
        dirs.clear()
    if here.name == "shared_qwen_inputs" and "manifest.json" in files:
        FOUND["manifest"].append(here / "manifest.json")
    if here.name == "cir_reranker_v10" and "summary.json" in files:
        FOUND["v10"].append(here)
    if here.name == "wemm_inputs" and "summary.json" in files:
        FOUND["wemm"].append(here)
    if SCORES in files and digest(here / SCORES) == SCORES_SHA:
        scores = here / SCORES
if any(len(paths) != 1 for paths in FOUND.values()):
    raise ValueError(f"Expected one copy of every input: {FOUND}")
print("Inputs located. Earlier V10 scores:", scores or "none, so the run takes about an hour longer", flush=True)
"""
STAGES = """
sys.path.insert(0, str(CODE / "kaggle"))
from wemm_data import comparison_settings
cfg = comparison_settings()
inputs = {name: str(FOUND[name][0]) for name in ("base", "v10", "wemm")} | ({"scores": str(scores)} if scores else {})
command = "from wemm_trial import main; import json, sys; a = sys.argv; main(a[1], a[2], a[3], json.loads(a[4]), json.loads(a[5]), a[6], a[7], float(a[8]))"
env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONPATH=os.pathsep.join(map(str, (CODE, CODE / "kaggle", deps))))
status = dict(source_sha256=SOURCE_SHA, commit=GIT_COMMIT, dirty=GIT_DIRTY, model_bundle_sha256=OFFLINE_SHA, stages={}, valid_for_submission=False)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# The current embedder picks the hard COCO photos, which join Visual with the new CIRCO queries. WeMM reads all COCO photos
# only after a pass on that merged set.
STEPS = [("encode", "circo", "qwen"), ("pool", "visual", "both"), ("encode", "visual", "wemm"), ("encode", "visual", "qwen"),
         ("rerank", "visual", "both"), ("encode", "circo", "wemm"), ("rerank", "circo", "both")]
# A failed stage must not fail the notebook: Kaggle then keeps every file that was already written.
for stage, which, model in STEPS:
    if (stage, which, model) == ("encode", "circo", "wemm") and not json.loads((OUTPUT_DIR / "summary.json").read_bytes())["run_circo"]:
        print("All COCO photos skipped, see summary.json", flush=True)
        break
    began, name = time.monotonic(), f"{stage} {which} {model}"
    code = subprocess.run([sys.executable, "-u", "-c", command, stage, which, model, json.dumps(cfg), json.dumps(inputs),
                           str(WORK / "run"), str(OUTPUT_DIR), str(STARTED)], env=env).returncode
    status["stages"][name] = {"exit_code": code, "minutes": round((time.monotonic() - began) / 60, 1)}
    status["minutes"] = round((time.monotonic() - STARTED) / 60, 1)
    (OUTPUT_DIR / "status.json").write_text(json.dumps(status, indent=1))
    print("STAGE", name, status["stages"][name], "total", status["minutes"], "min", flush=True)
    if code:
        break
"""


def build() -> dict[str, object]:
    if sha(PEFT) != PEFT_SHA:
        raise ValueError("Unexpected PEFT wheel")
    code = ROOT / "kaggle"
    data_bundle = source_bundle((CONFIG, OFFLINE, code / "wemm_data.py", code / "lora_data.py"))
    write_notebook(WORK / "inputs", INPUTS, "CS419 WeMM Inputs", [
        ("markdown", "purpose", "# Inputs of the WeMM-Embedding-2B trial\nThe public model, the CIRCO validation annotations and the COCO "
                                "unlabeled2017 photos at reading size. Academic use only."),
        ("code", "setup", SETUP), ("code", "source", bootstrap(*data_bundle)), ("code", "prepare", PREPARE),
    ], enable_internet=True)

    names = ("wemm_trial", "wemm_data", "vocab_prune", "embed_lora", "embed_lora_plan", "lora_data", "lora_v10_plan", "lora_vision")
    bundle, fingerprint = source_bundle((CONFIG, OFFLINE, ROOT / "configs" / PIPELINE, *(code / f"{name}.py" for name in names)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", "/working/wemm_trial"), ("/temp/cir_reranker", "/temp/wemm_trial"))
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    write_notebook(WORK / "run", RUN, "CS419 WeMM Trial", [
        ("markdown", "purpose", "# WeMM-Embedding-2B against the current Stage 1 embedder\nThe same V10 reranker scores 100 photos of each. "
                                "The rule was fixed before any WeMM score on Visual or CIRCO. Trains nothing and never opens PinPoint."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nSCORES = {SCORES!r}\nSCORES_SHA = {SCORES_SHA!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "stages", STAGES),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], dataset_sources=[f"{OWNER}/{PHOTO_DATASET}"],
       kernel_sources=[f"{OWNER}/{slug}" for slug in (INPUT_SLUG, V10_SLUG, SCORES_SLUG, INPUTS)])
    size = (WORK / "run" / f"{RUN}.ipynb").stat().st_size
    if size >= 1_000_000:
        raise ValueError("The notebook is too large for Kaggle")
    return {"source_sha256": fingerprint, "run_notebook_kb": round(size / 1e3), "folders": [str(WORK / "inputs"), str(WORK / "run")]}


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
