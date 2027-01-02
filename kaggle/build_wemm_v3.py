"""Build the private offline notebook of the WeMM query LoRA V3 on Bao's account. Uploads nothing.

    python -B kaggle/build_wemm_v3.py

V3 is V2-D plus a ranking loss on checked wrong photos. Every photo, pack and finished run it reads is already on Kaggle.
"""

from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import lzma
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_reranker_lora import INPUTS as BAO_QWEN, OWNER as BAO, ENV, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import WARM, replace, verify_notebook
from build_reranker_lora_v11 import RUNNER as V11_RUNNER
from build_shared_qwen_benchmark import ACCELERATOR, write_notebook
from build_wemm_lora import BAO_DATASETS, BAO_FILES, KEEP, MODULES, TRAIN, V2_CONFIGS, V2C_FILES, V2C_TRAIN, V2D_KEEP
from build_wemm_rounds import RUNS as EARLIER, SLUG as ROUNDS_SLUG
from build_wemm_v12d import LOCATE, SLUG as PAIR_SLUG, run_files
from cir_notebook import DOCKER_IMAGE
from lora_data import Guard, Row, read, save, sha
from lora_v11_plan import settings as v11_settings
from lora_v11_train import load_pack
from src.data.cir_train import load_queries, load_teacher, undisputed
from wemm_lora_plan import settings, total_parameters
import wemm_lora_v2b as variant

SLUG, TITLE, WORK = "cs419-wemm-query-lora-v3", "CS419 WeMM Query LoRA V3", ROOT / "outputs/wemm_lora_v3"
PACK, KEPT = ROOT / "outputs/reranker_lora_v11c/train/v11_train.bin", ROOT / "outputs/wemm_lora_v2d/keep" / KEEP
RUNS = EARLIER | {"rounds": (ROOT / "artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1", "wemm_v2d_rounds", (
    "lock.json", "scores_v12d/p_yes_new.jsonl", "val_vectors/gallery.npy", "val_vectors/references.npy"))}
PHOTOS = ("base", "coco", "lasco")
TRAIN_PLACES = ("base", "round1", "supplement", "own", "lasco", "wemm", "keep")
NEEDED = ("manifest", *dict.fromkeys((*PHOTOS, *TRAIN_PLACES)), "train_pack", "texts", "eval_pack", "mirror", *RUNS)
STAGES = """
hard = WORK / "hard.json"
hard.write_bytes(lzma.decompress(base64.b64decode(HARD, validate=True)))
if digest(hard) != HARD_SHA:
    raise ValueError("Changed photos for the ranking loss")
EVAL = "from wemm_v3_eval import main; import sys; main(sys.argv[1], sys.argv[2])"
TRAINED = OUTPUT_DIR / "lora"

def evaluate(name, names):
    arguments = dict(folders={k: PLACES[k] for k in names}, pack=(PLACES["eval_pack"], FILES["eval_pack"][1]), files=RUN_FILES,
                     trained=str(TRAINED), scratch=str(WORK / "eval"), out=str(OUTPUT_DIR), start=STARTED, stop_minutes=STOP_MINUTES)
    return stage(name, EVAL, name, json.dumps(arguments), minutes=KILL[name])

provenance = dict(variant="v3", commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA, train_pack_sha256=FILES["train_pack"][1],
                  texts_sha256=FILES["texts"][1], keep_sha256=FILES["keep"][1], hard_sha256=HARD_SHA, offline_sha256=OFFLINE_SHA, native_bf16=bf16)
# The training process receives train inputs only: no validation pack, no PinPoint path (DR-02).
TRAIN_CODE = ("from wemm_lora_train import run; from pathlib import Path as P; import json,sys; a=sys.argv; "
              "run({k: P(v) for k, v in json.loads(a[1]).items()}, P(a[2]), P(a[3]), P(a[4]), P(a[5]), float(a[6]), json.loads(a[7]))")
places = {k: PLACES[k] for k in TRAIN_PLACES} | {"hard": str(hard)}
if evaluate("precheck", (*PHOTOS, "wemm", "mirror", *RUN_FILES)):
    trained = stage("train", TRAIN_CODE, json.dumps(places), PLACES["train_pack"], PLACES["texts"], TRAINED, WORK / "train", STARTED,
                    json.dumps(provenance), minutes=KILL["train"])
    shutil.rmtree(WORK / "train", ignore_errors=True)
    if trained:
        evaluate("compare", (*PHOTOS, "wemm", *RUN_FILES))
"""


def runner() -> str:
    head, rest = V11_RUNNER.split("EVAL = ")
    return "import base64, lzma\n" + head + rest[rest.index("def stage("):rest.index("def evaluate(")] + STAGES


def hard_places() -> tuple[Row, Row]:
    """Positions of the checked wrong photos in every pack row, and their counts per source and origin."""
    Guard.assert_trainable("WeMM V3", PACK)
    cfg = variant.settings("v3")
    data = load_pack(PACK, V2C_FILES["train_pack"][1], v11_settings("v11c"))
    if data["schedule"] != cfg["schedule"]:
        raise ValueError("Another pack")
    Guard.assert_no_eval_overlap("WeMM V3", set(data["files"]) | {i.split(":", 1)[-1] for i in data["files"]})
    labels, teacher = {q["query_id"]: undisputed(q) for q in load_queries()}, load_teacher()
    places: Row = {"schedule": data["schedule"]}
    counts: dict[str, Counter[str]] = {"queries": Counter(), "pairs": Counter(), "origin": Counter()}
    for split in ("epoch", "probe"):
        places[split] = []
        for row in data[split]:
            q = labels[row["query_id"]]
            ids = variant.hard_ids(row, q, teacher.get(row["query_id"], {}).get("scores", {}), cfg["hard"]["max_teacher"])
            order = [i for i, _ in row["negatives"]]
            places[split].append([order.index(i) for i in ids])
            if split == "epoch":
                counts["queries"][row["source"]] += bool(ids)
                counts["pairs"][row["source"]] += len(ids)
                reviewed, big = set(q.get("reviewed_negative_ids") or ()), set(q.get("qwen32b_negative_ids") or ())
                counts["origin"].update("reviewed" if i in reviewed else "32B" if i in big else "8B" for i in ids)
    found = {k: sum(counts[k].values()) for k in ("queries", "pairs")}
    if found != cfg["hard"]["expected"]:
        raise ValueError(f"The checked wrong photos changed: {found}")
    return places, {k: dict(v) for k, v in counts.items()}


def build() -> Row:
    cfg, code, folder = variant.settings("v3"), ROOT / "kaggle", WORK / "bao_notebook"
    files = {k: BAO_FILES[k] for k in ("photos", "round1", "supplement", "own", "coco", "lasco", "model", "eval_pack")}
    files |= {k: V2C_FILES[k] for k in ("train_pack", "texts")} | {"keep": (KEEP, sha(KEPT))}
    earlier = read(RUNS["v2d"][0] / RUNS["v2d"][1] / "lora/summary.json")["provenance"]
    if [earlier[f"{k}_sha256"] for k in ("train_pack", "texts", "keep")] != [files[k][1] for k in ("train_pack", "texts", "keep")]:
        raise ValueError("The inputs differ from those of the V2-D run")
    places, counts = hard_places()
    blob = json.dumps(places, separators=(",", ":")).encode()
    runs = run_files(RUNS)
    bundle, fingerprint = source_bundle(
        (*(ROOT / "configs" / n for n in V2_CONFIGS),
         *(code / f"{n}.py" for n in (*MODULES, "wemm_v12d_eval", "wemm_v3_eval"))),
        embedded={ROOT / "configs/wemm_lora_v3.yaml": variant.v3_config()},
    )
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{WORK.name}"), ("/temp/cir_reranker", f"/temp/{WORK.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    names = {name: key for key, (_, name, _) in RUNS.items()}
    write_notebook(folder, SLUG, TITLE, [
        ("markdown", "purpose", f"# {TITLE}\nThe training of V2-D plus a ranking loss: the wrong photos that WeMM ranks highest must fall below the correct "
                                "ones. Only checked wrong photos count. One adapter is trained per loss weight. On the 1,403 validation queries, the "
                                "reranker V12-D scores 80 photos per query, and V3 replaces V2-D only when its gain is larger than sampling noise. "
                                "PinPoint IDs only fill the exclusion registry."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nNEEDED = {NEEDED!r}\nFILES = {files!r}\nRUN_NAMES = {names!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"RUN_FILES = {runs!r}\nSTOP_MINUTES, KILL = {cfg['stop_minutes']}, {cfg['kill_minutes']!r}\nPHOTOS, TRAIN_PLACES = {PHOTOS!r}, {TRAIN_PLACES!r}\n"
                        f"HARD_SHA = {hashlib.sha256(blob).hexdigest()!r}\nHARD = {base64.b64encode(lzma.compress(blob)).decode()!r}\n" + runner()),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{SLUG}",
       dataset_sources=[f"{BAO}/{d}" for d in (V2C_TRAIN, *BAO_DATASETS[1:], V2D_KEEP)],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d", PAIR_SLUG, ROUNDS_SLUG)])
    for cell in read(folder / f"{SLUG}.ipynb")["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), SLUG, "exec")
    verify_notebook(folder, SLUG, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, hard=counts, coverage=cfg["expected"], keep_queries=cfg["keep"]["queries"],
                  loss=cfg["loss"] | {"hard": cfg["hard"], "keep": cfg["keep"]["weights"]}, parameters=total_parameters("lora", settings()),
                  notebook_kb=round((folder / f"{SLUG}.ipynb").stat().st_size / 1e3), valid_for_submission=False)
    save(WORK / "build_bao.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
