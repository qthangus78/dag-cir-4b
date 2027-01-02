"""Build the private offline notebook that tests fewer scored photos and a second search for V2-D with V12-D on Bao's account. Uploads nothing, trains nothing.

    python -B kaggle/build_wemm_rounds.py              # validation, then PinPoint only when a cheaper setting won
    python -B kaggle/build_wemm_rounds.py --pinpoint   # report the rejected second search on the fixed 1,000 PinPoint queries

Every input is already on Kaggle: those of build_wemm_v12d.py and the output of that notebook.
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
from build_wemm_v12d import FILES, LOCATE, NEEDED, RUNS as EARLIER, SLUG as PAIR_SLUG, run_files, runner
from cir_notebook import DOCKER_IMAGE
from lora_data import Row, save

SLUG, TITLE, WORK = "cs419-wemm-v2d-v12d-rounds", "CS419 WeMM V2D V12D Rounds", ROOT / "outputs/wemm_v2d_rounds"
V2D, V12D = EARLIER["v2d"], EARLIER["v12d"]
RUNS = {"v2d": V2D, "v12d": V12D,
        "pair": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d/run-v1", "wemm_v2d_v12d", (
            "lock.json", "scores_v12d/p_yes_new.jsonl", "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl"))}
PLACES = (*NEEDED, "pair")
REPORT_SLUG, REPORT_TITLE, REPORT_WORK = "cs419-wemm-rounds-pinpoint", "CS419 WeMM Rounds PinPoint", ROOT / "outputs/wemm_rounds_pinpoint"
ROUNDS = {"rounds": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1", "wemm_v2d_rounds", ("lock.json",))}
PURPOSE = ("The query LoRA V2-D and the reranker V12-D, both trained earlier. One search with 70, 80 or 100 scored photos per query "
           "is compared with two searches: 50 photos are scored, the query vector moves towards the best 10 of them, the whole gallery "
           "is searched again and 20 new photos are scored. The rule was fixed before the run and reads the 1,403 validation queries. "
           "The fixed 1,000 PinPoint queries are ranked only when a cheaper setting wins, as a report. "
           "Nothing is trained and no PinPoint label is read.")
REPORT_PURPOSE = ("Report only. Validation already locked one search with 80 photos and rejected the second search. This notebook ranks the fixed "
                  "1,000 PinPoint queries with that second search, with the settings that validation picked. The lock does not change, "
                  "nothing is trained and no PinPoint label is read.")
STOP_MINUTES, KILL = 90, {"precheck": 25, "encode": 50, "compare": 80, "pinpoint": 100}


def stages(report: bool) -> str:
    text = runner("wemm_rounds_eval")
    return replace(text, ('("precheck", "encode", "compare", "pinpoint")', '("precheck", "report")')) if report else text


def build(report: bool = False) -> Row:
    slug, title, work = (REPORT_SLUG, REPORT_TITLE, REPORT_WORK) if report else (SLUG, TITLE, WORK)
    runs, places = (RUNS | ROUNDS, (*PLACES, *ROUNDS)) if report else (RUNS, PLACES)
    stop, kill = (40, {"precheck": 15, "report": 50}) if report else (STOP_MINUTES, KILL)
    files, code, folder = run_files(runs), ROOT / "kaggle", work / "bao_notebook"
    modules = (*MODULES, "wemm_v12d_eval", "wemm_rounds_eval")
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS), *(code / f"{n}.py" for n in modules)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{work.name}"), ("/temp/cir_reranker", f"/temp/{work.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names = {name: key for key, (_, name, _) in runs.items()}
    write_notebook(folder, slug, title, [
        ("markdown", "purpose", f"# {title}\n{REPORT_PURPOSE if report else PURPOSE}"),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {places!r}\nFILES = {FILES!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {files!r}\nSTOP_MINUTES, KILL = {stop}, {kill!r}\n" + stages(report)),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{slug}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-{d}" for d in ("eval", "photos", "lasco", "model")],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d", PAIR_SLUG, *([SLUG] if report else []))])
    verify_notebook(folder, slug, fingerprint, BAO)
    result = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, run_files=files, valid_for_submission=False)
    save(work / "build_bao.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1:] == ["--pinpoint"]), indent=1))
