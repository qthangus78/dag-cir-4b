"""Build the private offline notebook that scores the missing validation pairs of the third search. Uploads nothing, trains nothing.

    python -B kaggle/build_third_val.py
"""

from __future__ import annotations

import base64
import json
import lzma
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_wemm_rounds import (
    ACCELERATOR, BAO, BAO_QWEN, DOCKER_IMAGE, ENV, FILES, GALLERY_SLUG, LOCATE, MODULES, PAIR_SLUG, PLACES, RUNS, SETTINGS,
    SLUG as ROUNDS_SLUG, V2_CONFIGS, WARM, bootstrap, offline_install, replace, run_files, runner, source_bundle, verify_notebook, write_notebook,
)
from lora_data import Row, read, save, sha

SLUG, TITLE, WORK = "cs419-third-val", "CS419 Third Val", ROOT / "outputs/third_val"
STOP_MINUTES, KILL = 30, {"precheck": 15, "val": 40}


def stages() -> str:
    return replace(runner("third_val_eval"), ("# third_val_eval refuses to rank PinPoint before lock.json names one pair.", "# Validation only."),
                   ('("precheck", "encode", "compare", "pinpoint")', '("precheck", "val")'),
                   ("scratch=str(WORK", "selection=str(selection), scratch=str(WORK"),
                   ("def evaluate(name):", 'import lzma\nselection = WORK / "selection.json"\nselection.write_bytes(lzma.decompress(base64.b85decode(SELECTION)))\n\ndef evaluate(name):'))


def build() -> Row:
    chosen = read(WORK / "selection.json")
    if read(WORK / "lock.json")["selection_sha256"] != sha(WORK / "selection.json"):
        raise ValueError("The lists changed after the lock")
    runs = RUNS | {"rounds": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1", "wemm_v2d_rounds", (
        "lock.json", "scores_v12d/p_yes_new.jsonl", "val_vectors/gallery.npy", "val_vectors/references.npy"))}
    files, code, folder = run_files(runs), ROOT / "kaggle", WORK / "bao_notebook"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS),
                                         *(code / f"{n}.py" for n in (*MODULES, "wemm_v12d_eval", "wemm_rounds_eval", "third_val_eval"))))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{WORK.name}"), ("/temp/cir_reranker", f"/temp/{WORK.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names = {name: key for key, (_, name, _) in runs.items()}
    write_notebook(folder, SLUG, TITLE, [
        ("markdown", "purpose", f"# {TITLE}\nV12-D scores the validation pairs that a third search adds. "
                                "Nothing is trained or chosen here and PinPoint is not used."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {(*PLACES, 'rounds')!r}\nFILES = {FILES!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {files!r}\nSTOP_MINUTES, KILL = {STOP_MINUTES}, {KILL!r}\nSELECTION = {base64.b85encode(lzma.compress(json.dumps(chosen).encode(), preset=9)).decode()!r}\n" + stages()),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{SLUG}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-{d}" for d in ("eval", "photos", "lasco", "model")],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d", PAIR_SLUG, ROUNDS_SLUG)])
    verify_notebook(folder, SLUG, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, bytes=(folder / f"{SLUG}.ipynb").stat().st_size, valid_for_submission=False)
    save(WORK / "build_bao.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
