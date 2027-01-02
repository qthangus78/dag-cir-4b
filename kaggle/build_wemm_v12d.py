"""Build the private offline notebook that scores V2-D with the reranker V12-D on Bao's account. Uploads nothing, trains nothing.

    python -B kaggle/build_wemm_v12d.py

Every input is already on Kaggle: the validation packs of V2-B and the outputs of the finished V2-D and V12-D notebooks.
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
from build_reranker_lora_v11 import RUNNER as V11_RUNNER
from build_shared_qwen_benchmark import ACCELERATOR, write_notebook
from build_wemm_lora import BAO_FILES, BAO_LOCATE, V2_CONFIGS, MODULES
from cir_notebook import DOCKER_IMAGE
from lora_data import Row, read, save, sha

SLUG, TITLE, WORK = "cs419-wemm-v2d-v12d", "CS419 WeMM V2D V12D", ROOT / "outputs/wemm_v2d_v12d"
RUNS = {"v2d": (ROOT / "artifacts/kaggle/cs419-wemm-query-lora-v2d/run-v1", "wemm_lora_v2d", (
            "lock.json", "val_queries_base.npy", "val_queries_lora.npy", "lora/summary.json", "lora/keep_1/adapter_model.safetensors",
            "lora/keep_1/adapter_config.json", *(f"pinpoint_vectors_EVAL_ONLY/{n}" for n in ("gallery.npy", "queries.npy", "references.npy", "ids.json")))),
        "v12d": (ROOT / "artifacts/kaggle/cs419-reranker-lora-v12d/run-v1", "reranker_v12d", (
            "lock.json", "summary.json", "p_yes_v12d.jsonl", "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl", "epoch_1/adapter_model.safetensors",
            "epoch_1/adapter_config.json"))}
FILES = {k: BAO_FILES[k] for k in ("photos", "coco", "lasco", "model", "eval_pack")}
NEEDED = ("manifest", "base", "coco", "lasco", "wemm", "mirror", "eval_pack", "v2d", "v12d")
STOP_MINUTES, KILL = 170, {"precheck": 25, "encode": 70, "compare": 130, "pinpoint": 180}
# Both runs hold adapters of their own, so their folders are found by name and never searched for other inputs.
LOCATE = replace(
    BAO_LOCATE,
    ('{"adapter_model.safetensors": "v10", "images_0.zip": "mirror"}', '{"images_0.zip": "mirror"}'),
    ('"manifest")}\n', '"manifest", *RUN_NAMES.values())}\n'),
    ("    here = Path(folder)\n", "    here = Path(folder)\n    if RUN_NAMES.keys() & set(here.parts):\n        if here.name in RUN_NAMES:\n"
                                   "            FOUND[RUN_NAMES[here.name]].append(here)\n        continue\n"),
    ('"v10": FOUND["v10"].parent, ', ""))
STAGES = """
EVAL = "from wemm_v12d_eval import main; import sys; main(sys.argv[1], sys.argv[2])"

def evaluate(name):
    arguments = dict(folders={k: PLACES[k] for k in NEEDED if k not in ("manifest", "eval_pack")}, pack=(PLACES["eval_pack"], FILES["eval_pack"][1]),
                     files=RUN_FILES, scratch=str(WORK / "eval"), out=str(OUTPUT_DIR), start=STARTED, stop_minutes=STOP_MINUTES)
    return stage(name, EVAL, name, json.dumps(arguments), minutes=KILL[name])

# wemm_v12d_eval refuses to rank PinPoint before lock.json names one pair.
all(evaluate(name) for name in ("precheck", "encode", "compare", "pinpoint"))
"""


def runner(module: str = "wemm_v12d_eval") -> str:
    head, rest = V11_RUNNER.split("EVAL = ")
    return head + rest[rest.index("def stage("):rest.index("def evaluate(")] + STAGES.replace("wemm_v12d_eval", module)


def run_files(runs: Row = RUNS) -> dict[str, dict[str, str]]:
    """Digests of the files that the notebook reads from finished runs, checked on the downloaded copies."""
    found = {}
    for key, (folder, name, files) in runs.items():
        stored = read(folder / "metrics_local.json")["files_sha256"]
        found[key] = {f: stored[f"{name}/{f}"] for f in files}
        if any(sha(folder / name / f) != digest for f, digest in found[key].items()):
            raise ValueError(f"The downloaded {key} run changed")
    if read(RUNS["v12d"][0] / "reranker_v12d/validation.json")["chosen"] != "v12d":
        raise ValueError("V12-D did not replace V10")
    return found


def build() -> Row:
    files, code, folder = run_files(), ROOT / "kaggle", WORK / "bao_notebook"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS), *(code / f"{n}.py" for n in (*MODULES, "wemm_v12d_eval"))))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{WORK.name}"), ("/temp/cir_reranker", f"/temp/{WORK.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names = {name: key for key, (_, name, _) in RUNS.items()}
    write_notebook(folder, SLUG, TITLE, [
        ("markdown", "purpose", f"# {TITLE}\nThe query LoRA V2-D at strength 0.5 and the reranker V12-D, both trained earlier. V12-D scores the photos "
                                "found by the original WeMM and by V2-D on the 1,403 validation queries. V2-D is kept only when its gain is larger than "
                                "sampling noise. After that lock, both rank the fixed 1,000 PinPoint queries. Nothing is trained and no PinPoint label is read."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {NEEDED!r}\nFILES = {FILES!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {files!r}\nSTOP_MINUTES, KILL = {STOP_MINUTES}, {KILL!r}\n" + runner()),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{SLUG}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-{d}" for d in ("eval", "photos", "lasco", "model")],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d")])
    verify_notebook(folder, SLUG, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, run_files=files, valid_for_submission=False)
    save(WORK / "build_bao.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
