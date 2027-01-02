"""Build the private offline notebook that measures the reranker LoRA V12-D at strength 0.5 and 0.75 on Bao's account. Uploads nothing, trains nothing.

    python -B kaggle/build_wemm_strength.py

Every input is already on Kaggle: those of build_wemm_rounds.py and the output of that notebook.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_reranker_lora import INPUTS as BAO_QWEN, OWNER as BAO, ENV, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import WARM, replace, verify_notebook
from build_shared_qwen_benchmark import ACCELERATOR, write_notebook
from build_wemm_lora import V2_CONFIGS, MODULES
from build_wemm_rounds import PLACES as EARLIER_PLACES, RUNS as EARLIER, SLUG as ROUNDS_SLUG
from build_wemm_v12d import FILES, LOCATE, SLUG as PAIR_SLUG, run_files, runner
from cir_notebook import DOCKER_IMAGE
from lora_data import Row, save

SLUG, TITLE, WORK = "cs419-v12d-strength", "CS419 V12D Strength", ROOT / "outputs/v12d_strength"
RUNS = EARLIER | {"rounds": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1", "wemm_v2d_rounds", (
    "lock.json", "scores_v12d/p_yes_new.jsonl", "val_vectors/gallery.npy", "val_vectors/references.npy"))}
PLACES = (*EARLIER_PLACES, "rounds")
PURPOSE = ("The reranker LoRA V12-D was only measured at strength 1.0. This notebook scores the same 70 photos per query at strength 0.75 and 0.5. "
           "Every strength is also measured with two searches of 50 + 20 photos. The query LoRA V2-D stays as it is. The setting changes only "
           "when its gain on the 1,403 validation queries is larger than sampling noise, a rule fixed before the run. After that lock, all "
           "six settings rank the fixed 1,000 PinPoint queries as a report. Nothing is trained and no PinPoint label is read.")
STOP_MINUTES, KILL = 210, {"precheck": 25, "compare": 215, "pinpoint": 225}


def stages() -> str:
    return replace(runner("wemm_strength_eval"), ('("precheck", "encode", "compare", "pinpoint")', '("precheck", "compare", "pinpoint")'))


def build() -> Row:
    files, code, folder = run_files(RUNS), ROOT / "kaggle", WORK / "bao_notebook"
    modules = (*MODULES, "wemm_v12d_eval", "wemm_rounds_eval", "wemm_strength_eval")
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS), *(code / f"{n}.py" for n in modules)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{WORK.name}"), ("/temp/cir_reranker", f"/temp/{WORK.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names = {name: key for key, (_, name, _) in RUNS.items()}
    write_notebook(folder, SLUG, TITLE, [
        ("markdown", "purpose", f"# {TITLE}\n{PURPOSE}"),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {PLACES!r}\nFILES = {FILES!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {files!r}\nSTOP_MINUTES, KILL = {STOP_MINUTES}, {KILL!r}\n" + stages()),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{SLUG}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-{d}" for d in ("eval", "photos", "lasco", "model")],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d", PAIR_SLUG, ROUNDS_SLUG)])
    verify_notebook(folder, SLUG, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, run_files=files, valid_for_submission=False)
    save(WORK / "build_bao.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
