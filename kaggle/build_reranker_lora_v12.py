"""Build the private offline notebook of reranker LoRA V12 or V12-D for Bao's Kaggle account (ADR 0037). Uploads nothing.

    python -B kaggle/build_reranker_lora_v12.py
    python -B kaggle/build_reranker_lora_v12.py --v12d   # V11-C pack, the train data of WeMM V2-C and V2-D

V12 trains on the V11-B pack that this account already holds. One small new dataset carries the stored WeMM lists of the
1,403 validation queries and their V10 scores. The notebook trains, compares V12 with V10, then reports 1,000 PinPoint queries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_reranker_lora import INPUTS as BAO_QWEN, OWNER as BAO, ENV, PEFT, PEFT_SHA, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import WARM, replace, verify_notebook
from build_reranker_lora_v11 import CONFIG_NAMES as V11_CONFIGS, MODULES as V11_MODULES, TRAINING as V11_TRAINING
from build_shared_qwen_benchmark import ACCELERATOR, write_notebook
from build_v11_pack import WORK as PACKS
from build_wemm_lora import BAO_FILES, BAO_LOCATE, V2C_FILES, V2C_TRAIN
from cir_notebook import DOCKER_IMAGE
from lora_data import Row, read, save, sha
from lora_v11_plan import PACK_OF, balance, images, settings
from lora_v11_train import load_pack
from v12_eval import BASELINE, RECORDS, stored

SLUG, VAL_SLUG, VAL_FILE = "cs419-reranker-lora-v12", "cs419-reranker-v12-val", "v12_val.bin"
WORK = ROOT / "outputs/reranker_lora_v12"
WEMM_V1 = ROOT / "artifacts/kaggle/cs419-wemm-query-lora/run-v1/wemm_lora"
LISTS = WEMM_V1 / "val_wemm_top100.jsonl"
V10_SCORES = WEMM_V1 / "scores/p_yes_new.jsonl"
MODULES, CONFIG_NAMES = (*V11_MODULES, "v12_eval"), (*V11_CONFIGS, "reranker_lora_v12.yaml")
VAL_SHA = "fe554ed6ab664c50ef770fa02f8e5e4ec097cf42f55cbf0a24b0c0c0b503e745"   # uploaded with V12
INPUTS = ("round1", "supplement", "own", "photos", "coco", "lasco", "train_pack", "eval_pack")
DATASETS = ("cs419-wemm-v2b-train", "cs419-wemm-v2b-eval", "cs419-wemm-v2b-teacher-photos", "cs419-wemm-v2b-photos",
            "cs419-wemm-v2b-lasco", VAL_SLUG)
NEEDED = ("manifest", "base", "round1", "supplement", "own", "lasco", "coco", "train_pack", "eval_pack", "mirror", "val_lists")
# V12 opens neither the embedder nor the V10 adapter.
LOCATE = replace(
    BAO_LOCATE,
    ('{"adapter_model.safetensors": "v10", "images_0.zip": "mirror"}', '{"images_0.zip": "mirror"}'),
    ('for key, folder in (("photos", WORK / "photos"), ("model", WORK / "model")):', 'for key, folder in (("photos", WORK / "photos"),):'),
    ('"wemm": WORK / "model/wemm_inputs", "v10": FOUND["v10"].parent, ', ""))
TRAINING = replace(
    V11_TRAINING,
    ("from v11_eval import main", "from v12_eval import main"),
    ('float(a[5]), json.loads(a[6]))")', "float(a[5]), json.loads(a[6]), 'v12')\")"),
    ('evaluate("precheck", ("base", "coco", "lasco", "wemm", "mirror"), "", "precheck")',
     'evaluate("precheck", ("base", "coco", "lasco", "mirror", "val_lists"), "", "precheck")'),
    ('''    if evaluate("shortlist", ("base", "coco", "lasco", "wemm"), OUTPUT_DIR, "shortlist"):
        shutil.rmtree(WORK / "shortlist", ignore_errors=True)
        evaluate("validate", ("base", "coco", "lasco"), OUTPUT_DIR, "validate")
        shutil.rmtree(WORK / "validate", ignore_errors=True)
        # v11_eval refuses to open PinPoint before lock.json names the trained checkpoint.
        evaluate("pinpoint", ("mirror",), OUTPUT_DIR, "report")
''', '''    evaluate("validate", ("base", "coco", "lasco", "val_lists"), OUTPUT_DIR, "validate")
    shutil.rmtree(WORK / "validate", ignore_errors=True)
    # v11_eval refuses to open PinPoint before lock.json names the trained checkpoint.
    evaluate("pinpoint", ("mirror",), OUTPUT_DIR, "report")
'''))


def training(version: str) -> str:
    """The run cell. V12-D passes its name to both kinds of child process."""
    if version == "v12":
        return TRAINING
    return replace(TRAINING, ("json.loads(a[6]), 'v12')", f"json.loads(a[6]), {version!r})"), ("float(a[8]))", f"float(a[8]), {version!r})"))


def write_val_lists(path: Path) -> None:
    """Fixed member dates keep the same bytes on every build."""
    raw = LISTS.read_bytes()
    wanted = {(r["query_id"], i) for r in map(json.loads, raw.splitlines()) for i in r["candidate_ids"]}
    with V10_SCORES.open(encoding="utf-8") as stream:   # it also holds photos of the second search round
        kept = [row for row in map(json.loads, stream) if (row[0], row[1]) in wanted]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo(RECORDS), raw, compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo(BASELINE), "".join(json.dumps(row) + "\n" for row in kept), compress_type=ZIP_DEFLATED)
    stored(path, settings("v12")["evaluation"])
    save(path.parent / "dataset-metadata.json", dict(
        id=f"{BAO}/{VAL_SLUG}", title="CS419 Reranker V12 Val", licenses=[{"name": "other"}],
        description="Private validation lists and V10 scores. Never used for training. No labels."))


def coverage(rows: list[Row]) -> Row:
    """Label weight per source after balancing. Refuse a source whose correct photos outweigh its wrong ones."""
    report: Row = {}
    for source in sorted({r["source"] for r in rows}):
        group = [balance(r) for r in rows if r["source"] == source]
        right, wrong = (sum(w for r in group for _, w in r[key]) for key in ("positives", "negatives"))
        if abs(right - wrong) > 1e-6 * max(1.0, wrong):
            raise ValueError(f"Unbalanced labels in {source}: {right} against {wrong}")
        report[source] = dict(queries=len(group), without_label_loss=sum(not r["negatives"] for r in group), weight=round(wrong, 1))
    return report


def build(version: str = "v12") -> Row:
    new = version == "v12d"
    work, slug, title = (WORK.with_name("reranker_lora_v12d"), f"{SLUG}d", "CS419 Reranker LoRA V12D") if new else (WORK, SLUG, "CS419 Reranker LoRA V12")
    held = BAO_FILES | ({"train_pack": V2C_FILES["train_pack"]} if new else {})
    root = PACKS.with_name(f"reranker_lora_{PACK_OF[version]}") if new else PACKS
    packs, cfg = read(root / "packs.json"), settings(version)
    local = {name: ROOT / packs[name]["path"].replace("\\", "/") for name in ("train", "eval")}
    for name, path in local.items():
        if not packs[name]["sha256"] == sha(path) == held[f"{name}_pack"][1]:
            raise ValueError(f"The local {name} pack differs from the copy on Bao's account")
    if sha(PEFT) != PEFT_SHA:
        raise ValueError("Unexpected PEFT wheel")
    data = load_pack(local["train"], packs["train"]["sha256"], settings(PACK_OF[version]))
    labels = coverage(data["epoch"])
    val = WORK / "val" / VAL_FILE
    write_val_lists(val)
    if sha(val) != VAL_SHA:
        raise ValueError("The validation lists differ from the copy on Bao's account")
    files = {key: held[key] for key in INPUTS} | {"val_lists": (VAL_FILE, VAL_SHA)}
    configs = (*CONFIG_NAMES, "reranker_lora_v11c.yaml", "reranker_lora_v12d.yaml") if new else CONFIG_NAMES

    code = ROOT / "kaggle"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in configs), *(code / f"{n}.py" for n in MODULES)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/reranker_{version}"), ("/temp/cir_reranker", f"/temp/reranker_{version}"),
                  ("free < 8*2**30", "free < 30*2**30"))   # the photo archive is unpacked first
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    folder = work / slug
    write_notebook(folder, slug, title, [
        ("markdown", "purpose", f"# {title}\nOne epoch on repaired 8B lists, with equal label weight for correct and wrong photos. "
                                "Validation compares it with V10 on the same 1,403 lists. The checkpoint is locked before a separate process "
                                "scores 1,000 PinPoint queries for the report. No PinPoint label is read."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"FILES = {files!r}\nNEEDED = {NEEDED!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"TRAIN_SHA = {files['train_pack'][1]!r}\nEVAL_SHA = {files['eval_pack'][1]!r}\nKILL = {cfg['kill_minutes']!r}\n" + training(version)),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{slug}",
       dataset_sources=[f"{BAO}/{d}" for d in ((V2C_TRAIN, *DATASETS[1:]) if new else DATASETS)],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG)])
    verify_notebook(folder, slug, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, files=files, labels=labels,
                  queries=len(data["epoch"]), pairs=sum(len(images(balance(r))) for r in data["epoch"]),
                  val_megabytes=round(val.stat().st_size / 1e6, 1), valid_for_submission=False)
    save(work / "build.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v12d", action="store_true", help="Train on the V11-C pack.")
    print(json.dumps(build("v12d" if parser.parse_args().v12d else "v12"), indent=1))
