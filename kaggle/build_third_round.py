"""Build the private offline notebook that scores the photos of a third search, 50 + 20 + 20. Uploads nothing, trains nothing.

    python -B kaggle/build_third_round.py

`outputs/third_round/candidates.npz` holds the photos, found locally without labels. The lock and the metrics are computed locally.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import gallery_ids
from build_wemm_rounds import (
    ACCELERATOR, BAO, BAO_QWEN, DOCKER_IMAGE, ENV, FILES, GALLERY_SLUG, LOCATE, MODULES, PAIR_SLUG, PLACES, RUNS, SETTINGS,
    SLUG as ROUNDS_SLUG, V2_CONFIGS, WARM, bootstrap, offline_install, replace, run_files, runner, source_bundle, verify_notebook, write_notebook,
)
from cluster_rounds import digest
from lora_data import Row, save, sha
from third_round_eval import pack_rows, unpack_rows

SLUG, TITLE, WORK = "cs419-third-round", "CS419 Third Round", ROOT / "outputs/third_round"
DATA_SLUG, DATA_TITLE, CANDIDATES = "cs419-third-round-candidates", "CS419 Third Round Candidates", "third_round_candidates.json"
STOP_MINUTES, KILL = 80, {"precheck": 15, "pinpoint": 110}   # PinPoint stops between chunks after 80 minutes of its own


def packed() -> str:
    """The candidate file of the private dataset, without labels. Returns its digest."""
    with np.load(WORK / "candidates.npz") as z:
        rows, queries = z["pinpoint"], [str(q) for q in z["pin_ids"]]
    text = pack_rows(rows)
    if not np.array_equal(unpack_rows(text), np.sort(rows, axis=1)):
        raise ValueError("Packing changed the rows")
    folder = WORK / "bao_dataset"
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / CANDIDATES, dict(pinpoint=dict(rows=text, queries=digest(queries), gallery=digest(gallery_ids()))))
    save(folder / "dataset-metadata.json", dict(title=DATA_TITLE, id=f"{BAO}/{DATA_SLUG}", licenses=[dict(name="other")]))
    return sha(folder / CANDIDATES)


def stages() -> str:
    return replace(runner("third_round_eval"), ("# third_round_eval refuses to rank PinPoint before lock.json names one pair.", "# Scores only: nothing is ranked here."),
                   ('("precheck", "encode", "compare", "pinpoint")', '("precheck", "pinpoint")'),
                   ("scratch=str(WORK", "candidates=str(chosen), scratch=str(WORK"),
                   ("def evaluate(name):", 'chosen, = INPUT.rglob(CANDIDATES)\nassert hashlib.sha256(chosen.read_bytes()).hexdigest() == CANDIDATES_SHA\n\ndef evaluate(name):'))


def build() -> Row:
    runs = RUNS | {"rounds": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1", "wemm_v2d_rounds", (
        "lock.json", "scores_v12d/p_yes_new.jsonl", "val_vectors/gallery.npy", "val_vectors/references.npy"))}
    files, code, folder = run_files(runs), ROOT / "kaggle", WORK / "bao_notebook"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS), *(code / f"{n}.py" for n in (
        *MODULES, "wemm_v12d_eval", "wemm_rounds_eval", "round_scores", "cluster_rounds", "third_round_eval"))))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{WORK.name}"), ("/temp/cir_reranker", f"/temp/{WORK.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names, digest_ = {name: key for key, (_, name, _) in runs.items()}, packed()
    write_notebook(folder, SLUG, TITLE, [
        ("markdown", "purpose", f"# {TITLE}\nV12-D scores the 20 photos of a third search for 7,635 PinPoint queries. "
                                "Nothing is trained or chosen here and no PinPoint label is read."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {(*PLACES, 'rounds')!r}\nFILES = {FILES!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {files!r}\nSTOP_MINUTES, KILL = {STOP_MINUTES}, {KILL!r}\nCANDIDATES, CANDIDATES_SHA = {CANDIDATES!r}, {digest_!r}\nimport hashlib\n" + stages()),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{SLUG}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-{d}" for d in ("eval", "photos", "lasco", "model")] + [f"{BAO}/{DATA_SLUG}"],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d", PAIR_SLUG, ROUNDS_SLUG)])
    verify_notebook(folder, SLUG, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, candidates_sha256=digest_,
                  bytes=(folder / f"{SLUG}.ipynb").stat().st_size, valid_for_submission=False)
    save(WORK / "build_bao.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
