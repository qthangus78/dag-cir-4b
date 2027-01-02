"""Build the private offline notebook of LoRA V11-B: V11 on the repaired data pack (ADR 0028). Uploads nothing.

    python kaggle/build_v11_pack.py --output outputs/reranker_lora_v11b   # first, writes the two data packs
    python kaggle/build_reranker_lora_v11.py

The notebook trains V11-B, scores the 1,403 validation queries on WeMM lists, then reports the fixed 1,000 PinPoint queries.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_reranker_lora import ENV, PEFT, PEFT_SHA, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import SUPPLEMENT_SLUG, WARM, replace, verify_notebook
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from build_v11_pack import EVAL_SLUG, TRAIN_SLUG, WORK
from build_wemm_lasco import INPUTS as LASCO_INPUTS
from build_wemm_trial import INPUTS as WEMM_INPUTS
from cir_notebook import DOCKER_IMAGE
from lora_data import Row, read, sha
from lora_v10_plan import TRAIN
from lora_v11_plan import settings

SLUG = "cs419-reranker-lora-v11b"
MODULES = ("lora_v11_plan", "lora_v11_train", "v11_eval", "lora_v10_plan", "lora_v10_train", "lora_train", "lora_eval", "lora_data",
           "lora_vision", "embed_lora", "embed_lora_plan", "embed_lora_pinpoint", "wemm_trial", "wemm_data", "vocab_prune")
CONFIG_NAMES = ("reranker_lora_v11.yaml", "wemm_v10.yaml", "shared_qwen_lora_v10_d100.yaml")

# One pass over the mount. Every input must be there exactly once before the GPU does any work.
LOCATE = """
FOUND = {name: [] for name in NEEDED}
MARKS = {"embed_teacher_input.bin": "round1", "fashioniq-addition.bin": "supplement", "embed_lora_input.bin": "own",
         "train2014.zip": "lasco", "coco_unlabeled2017.zip": "coco", "v11_train.bin": "train_pack", "v11_eval.bin": "eval_pack"}
for folder, dirs, files in os.walk(INPUT):
    here, names = Path(folder), {*dirs, *files}
    if TRAIN in dirs:
        FOUND["base"].append(here)
        dirs.clear()
        continue
    if here.name == "shared_qwen_inputs" and "manifest.json" in files:
        FOUND["manifest"].append(here / "manifest.json")
    if here.name == "wemm_inputs" and "summary.json" in files:
        FOUND["wemm"].append(here)
    if "images_0.zip" in files:
        FOUND["mirror"].append(here.parent)
    for name in names & MARKS.keys():
        FOUND[MARKS[name]].append(here / name)
if any(len(paths) != 1 for paths in FOUND.values()):
    raise ValueError(f"Expected one copy of every input: {FOUND}")
PLACES = {name: str(paths[0]) for name, paths in FOUND.items()}
print("Inputs located", round(time.monotonic() - STARTED), "s", flush=True)
"""

RUNNER = """
env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONPATH=os.pathsep.join(map(str, (CODE, CODE / "kaggle", deps))))
status = dict(source_sha256=SOURCE_SHA, commit=GIT_COMMIT, dirty=GIT_DIRTY, model_bundle_sha256=OFFLINE_SHA, stages={}, valid_for_submission=False)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL = "from v11_eval import main; import json,sys; a=sys.argv; main(a[1], json.loads(a[2]), a[3], a[4], a[5], a[6], a[7], float(a[8]))"

def stage(name, code, *arguments, minutes):
    # A failed step must not fail the notebook: Kaggle then keeps every file that was already written.
    began = time.monotonic()
    try:
        exit_code = subprocess.run([sys.executable, "-u", "-c", code, *map(str, arguments)], env=env,
                                   timeout=max(1, minutes * 60 - (began - STARTED))).returncode
    except subprocess.TimeoutExpired:
        exit_code = "timeout"
    status["stages"][name] = dict(exit_code=exit_code, minutes=round((time.monotonic() - began) / 60, 1))
    status["minutes"] = round((time.monotonic() - STARTED) / 60, 1)
    (OUTPUT_DIR / "status.json").write_text(json.dumps(status, indent=1))
    print("STAGE", name, status["stages"][name], "total", status["minutes"], "min", flush=True)
    return exit_code == 0

def evaluate(name, names, trained, scratch):
    places = {k: PLACES[k] for k in names}
    return stage(name, EVAL, name, json.dumps(places), PLACES["eval_pack"], EVAL_SHA, trained, WORK / scratch, OUTPUT_DIR, STARTED, minutes=KILL[name])
"""

TRAINING = RUNNER + """
from src.submission.config_trace import load_traced_config
yamls = [load_traced_config(path.relative_to(CODE), root=CODE)[1] for path in sorted((CODE / "configs").glob("*.yaml"))]
provenance = dict(commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA, training_yamls=yamls, train_pack_sha256=TRAIN_SHA,
                  offline_sha256=OFFLINE_SHA, native_bf16=bf16)
# The training process receives train inputs only: no validation pack, no PinPoint path (DR-02).
TRAIN_CODE = ("from lora_v11_train import run; from pathlib import Path as P; import json,sys; a=sys.argv; "
              "run({k: P(v) for k, v in json.loads(a[1]).items()}, P(a[2]), P(a[3]), P(a[4]), float(a[5]), json.loads(a[6]))")
train_places = {k: PLACES[k] for k in ("base", "round1", "supplement", "own", "lasco")}
ready = evaluate("precheck", ("base", "coco", "lasco", "wemm", "mirror"), "", "precheck")
if ready and stage("train", TRAIN_CODE, json.dumps(train_places), PLACES["train_pack"], OUTPUT_DIR, WORK / "train", STARTED, json.dumps(provenance), minutes=KILL["train"]):
    shutil.rmtree(WORK / "train", ignore_errors=True)
    if evaluate("shortlist", ("base", "coco", "lasco", "wemm"), OUTPUT_DIR, "shortlist"):
        shutil.rmtree(WORK / "shortlist", ignore_errors=True)
        evaluate("validate", ("base", "coco", "lasco"), OUTPUT_DIR, "validate")
        shutil.rmtree(WORK / "validate", ignore_errors=True)
        # v11_eval refuses to open PinPoint before lock.json names the trained checkpoint.
        evaluate("pinpoint", ("mirror",), OUTPUT_DIR, "report")
"""


def build() -> Row:
    packs = read(WORK / "packs.json")
    for name in ("train", "eval"):
        if sha(ROOT / packs[name]["path"]) != packs[name]["sha256"]:
            raise ValueError("Rerun build_v11_pack.py")
    if sha(PEFT) != PEFT_SHA:
        raise ValueError("Unexpected PEFT wheel")
    if sum(settings()["queries"]["expected"].values()) != packs["plan"]["queries"]:
        raise ValueError("The packs were built with another config")
    code = ROOT / "kaggle"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in CONFIG_NAMES), *(code / f"{n}.py" for n in MODULES)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", "/working/reranker_v11"), ("/temp/cir_reranker", "/temp/reranker_v11"))
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    needed = ("manifest", "base", "round1", "supplement", "own", "lasco", "coco", "wemm", "train_pack", "eval_pack", "mirror")
    folder = WORK / SLUG
    write_notebook(folder, SLUG, "CS419 Reranker LoRA V11-B", [
        ("markdown", "purpose", "# LoRA V11-B\nOne epoch on 8B lists of 32 photos, then validation on 1,403 queries with WeMM lists. "
                                "The checkpoint is locked before a separate process scores 1,000 PinPoint queries for the report."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nNEEDED = {needed!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"TRAIN_SHA = {packs['train']['sha256']!r}\nEVAL_SHA = {packs['eval']['sha256']!r}\n"
                        f"KILL = {settings()['kill_minutes']!r}\n" + TRAINING),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       dataset_sources=[f"{OWNER}/{d}" for d in ("cs419-cir-train-val-v4", "cs419-embed-teacher-input", SUPPLEMENT_SLUG,
                                                "cs419-embed-lora-input", TRAIN_SLUG, EVAL_SLUG)],
       kernel_sources=[f"{OWNER}/{k}" for k in (INPUT_SLUG, WEMM_INPUTS, LASCO_INPUTS, GALLERY_SLUG)])
    verify_notebook(folder, SLUG, fingerprint)
    return dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint,
                kilobytes=round((folder / f"{SLUG}.ipynb").stat().st_size / 1e3))


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
