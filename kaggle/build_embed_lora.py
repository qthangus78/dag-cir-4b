"""Pack the chosen train queries and build the private, offline notebook of the embedder LoRA. See embed_lora.py.

    python kaggle/build_embed_lora.py

The train photos are already in private datasets of the account. The pack holds text, IDs, teacher scores and the few
photos that no dataset has. After training, a second process measures the locked choice on 1,000 PinPoint queries. It
needs a pack with stored vectors, and the CPU notebook that mirrors the PinPoint photos.
The script only writes local files. It uploads nothing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace as changed
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import numpy as np

from build_reranker_lora import ENV, PEFT, PEFT_SHA, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import SLUG as V10_SLUG, SUPPLEMENT_SLUG, WARM, replace
from build_pinpoint_shared_qwen import GALLERY_SLUG, write_gallery
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from cir_notebook import DOCKER_IMAGE
from embed_lora import PIPELINE, VAL, settings
from embed_lora_pinpoint import GALLERY, SAMPLE
from embed_lora_plan import make_sample, pick_queries
from lora_data import read, save, sha
from lora_v10_plan import TRAIN
from scripts.prepare_embed_train import Guard, guard_images
from src.pipeline.stages import Stage1Record

DATA = ROOT / "data/embed_train_v1"
WORK = ROOT / "outputs/embed_lora"
ROUND2 = ROOT / "outputs/embed_teacher_round2/dataset/embed_teacher_round2.bin"
ARCHIVE, DATASET, KERNEL = "embed_lora_input.bin", "cs419-embed-lora-input", "cs419-embed-query-lora"
PINPOINT_DATASET = "cs419-embed-lora-pinpoint-eval"
SAMPLE_FOLDER = ROOT / "artifacts/kaggle/cir-reranker-lora/v9c/pinpoint-1000"
V10_SCORES = ROOT / "artifacts/kaggle/cir-reranker-lora/run-v10-pinpoint-results/pinpoint_v10"
FIELDS = ("query_id", "source", "reference_ids", "modification_text", "positive_ids", "hard_negative_ids", "hard_negative_weights",
          "ignore_ids", "target_copy_ids", "teacher_ids", "teacher_scores", "base_rank")

LOCATE = """
TRAIN_INPUTS = ("base", "v10", "round1", "supplement", "pack")
FOUND = {name: [] for name in ("manifest", *TRAIN_INPUTS, "sample", "mirror")}
FILES = {"embed_teacher_input.bin": "round1", "fashioniq-addition.bin": "supplement", ARCHIVE: "pack"}
EVAL_ONLY = {SAMPLE: "sample", "pinpoint_gallery_manifest.json": "mirror"}
for folder, dirs, files in os.walk(INPUT):
    here = Path(folder)
    if TRAIN in dirs:
        FOUND["base"].append(here)
        dirs.clear()
    if here.name == "shared_qwen_inputs" and "manifest.json" in files:
        FOUND["manifest"].append(here / "manifest.json")
    if here.name == "cir_reranker_v10" and "summary.json" in files:
        FOUND["v10"].append(here)
    for name in FILES.keys() & set(files):
        FOUND[FILES[name]].append(here / name)
    for name in EVAL_ONLY.keys() & set(files):
        FOUND[EVAL_ONLY[name]].append(here)
if any(len(paths) != 1 for paths in FOUND.values()):
    raise ValueError(f"Expected one copy of every input: {FOUND}")
if digest(FOUND["sample"][0] / SAMPLE) != SAMPLE_SHA:
    raise ValueError("Unexpected PinPoint sample")
print("Inputs located", round(time.monotonic() - STARTED), "s", flush=True)
"""
RUN = """
# The training process receives train inputs only. PinPoint is opened by the next cell, after training has ended.
folders = {name: str(FOUND[name][0]) for name in TRAIN_INPUTS}
provenance = dict(commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA, model_bundle_sha256=OFFLINE_SHA, pack_sha256=PACK_SHA)
command = [sys.executable, "-u", "-c",
    "from embed_lora import run; from pathlib import Path; import sys, json; "
    "run({k: Path(v) for k, v in json.loads(sys.argv[1]).items()}, Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), json.loads(sys.argv[5]))",
    json.dumps(folders), str(OUTPUT_DIR), str(WORK / "run"), str(STARTED), json.dumps(provenance)]
env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True",
           PYTHONPATH=os.pathsep.join(map(str, (CODE, CODE / "kaggle", deps))))
# A failed stage must not fail the notebook: Kaggle then keeps every file that was already written.
result = subprocess.run(command, env=env)
print("Exit code", result.returncode, "after", round((time.monotonic() - STARTED) / 60, 1), "min", flush=True)
"""
MEASURE = """
folders = {name: str(FOUND[name][0]) for name in ("v10", "sample", "mirror")}
command = [sys.executable, "-u", "-c",
    "from embed_lora_pinpoint import run; from pathlib import Path; import sys, json; "
    "run({k: Path(v) for k, v in json.loads(sys.argv[1]).items()}, Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5]))",
    json.dumps(folders), str(OUTPUT_DIR), str(OUTPUT_DIR / "pinpoint"), str(WORK / "pinpoint_run"), str(STARTED)]
result = subprocess.run(command, env=env)
print("PinPoint exit code", result.returncode, "after", round((time.monotonic() - STARTED) / 60, 1), "min", flush=True)
"""


def pack() -> dict[str, object]:
    cfg = settings()
    Guard.assert_trainable("Embedder LoRA", DATA)
    if read(DATA / "summary.json")["stage"] != "final":
        raise ValueError("The train labels are not final")
    queries, corpus = read(DATA / "queries_train.json"), read(DATA / "corpus_train.json")
    nearest = np.load(DATA / "nearest_100.npy")
    if len(nearest) != len(queries) or not all(q["train_eligible"] and q.get("original_split") != "val" for q in queries):
        raise ValueError("Unexpected train rows")
    chosen = pick_queries(queries, cfg["queries"])
    rows = [{k: queries[n][k] for k in FIELDS} for n in chosen]
    gallery = [c["image_id"] for c in corpus]
    local = {c["image_id"]: DATA / c["image_path"] for c in corpus}
    local |= {i: DATA / p for n in chosen for i, p in zip(queries[n]["reference_ids"], queries[n]["reference_paths"], strict=True)}
    with ZipFile(ROUND2) as archive:
        places = json.loads(archive.read("manifest.json"))["files"]
    validation = read(ROOT / "data" / VAL / "queries_val.json")
    if shared := local.keys() & {i for q in validation for i in (*q["reference_ids"], *q["positive_ids"])}:
        raise ValueError(f"{len(shared)} train photos belong to validation queries")
    guard_images("Embedder LoRA", local)
    own = sorted(local.keys() - places.keys())
    files = {i: places[i] if i in places else ["own", f"photos/{n}{local[i].suffix}"] for n, i in enumerate(sorted(local))}
    # Build every sample once here, so a bad label fails now and not on the GPU.
    place = {i: n for n, i in enumerate(gallery)}
    paths = {i: str(p) for i, p in local.items()}
    samples = [make_sample(q, row, place, paths, cfg["queries"])
               for q, row in zip(rows, nearest[chosen], strict=True)]

    folder = WORK / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    stream = BytesIO()
    np.save(stream, nearest[chosen])
    with ZipFile(folder / ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps({"queries": rows, "gallery_ids": gallery, "files": files}, ensure_ascii=False, separators=(",", ":")))
        archive.writestr("nearest_100.npy", stream.getvalue())
        for i in own:
            archive.write(local[i], files[i][1], compress_type=ZIP_STORED)
    save(folder / "dataset-metadata.json", {
        "title": "CS419 embed LoRA input", "id": f"{OWNER}/{DATASET}", "licenses": [{"name": "other"}],
        "subtitle": "Private academic train queries and photo identifiers",
        "description": "Query text, photo identifiers and teacher scores of CIRR, FashionIQ, M-FashionIQ and MERIT train data, "
                       "for an academic course project. Original terms apply."})
    report = {"archive_sha256": sha(folder / ARCHIVE), "megabytes": round((folder / ARCHIVE).stat().st_size / 1e6, 1),
              "queries": len(rows), "by_source": dict(Counter(q["source"] for q in rows)), "gallery": len(gallery),
              "photos": len(files), "own_photos": len(own), "double_weight": sum(s.weight > 1 for s in samples),
              "steps": -(-len(rows) // cfg["batch"]) * cfg["epochs"], "queries_sha256": sha(DATA / "queries_train.json")}
    save(WORK / "expected.json", report)
    return report


def pinpoint_pack() -> dict[str, object]:
    """Stored results of the original pipeline on the fixed sample. Nothing here is read by the training process."""
    source, = (SAMPLE_FOLDER / "bao-v5-v3").rglob("query_embeddings.npy")
    preflight = read(SAMPLE_FOLDER / "shortlist-upload/pinpoint_v9c_embedding_preflight.json")
    shortlist, vectors = SAMPLE_FOLDER / "shortlist-upload/pinpoint_v9c_shortlist.jsonl", source.parent / "gallery/embeddings.npy"
    scores = V10_SCORES / "stage2.jsonl"
    if (sha(shortlist) != preflight["stage1_sha256"] or sha(vectors) != preflight["gallery_embeddings_sha256"]
            or sha(scores) != read(V10_SCORES / "metrics_DO_NOT_SUBMIT.json")["stage2_sha256"]):
        raise ValueError("Unexpected PinPoint sources")
    records = [Stage1Record.from_json(line) for line in shortlist.read_text(encoding="utf-8").splitlines()]
    rows = {r["query_id"]: r for line in scores.read_text(encoding="utf-8").splitlines() if (r := json.loads(line))}
    if len(records) != 1000 or any(rows[r.query_id]["stage1_ids"] != r.candidate_ids for r in records):
        raise ValueError("The V10 scores belong to another shortlist")
    folder = WORK / "pinpoint"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / GALLERY, np.load(vectors, mmap_mode="r").astype(np.float16))
    save(folder / SAMPLE, {
        "gallery_ids": read(vectors.parent / "index_metadata.json")["image_ids"], "gallery_sha256": sha(folder / GALLERY),
        "parquet_sha256": preflight["parquet_sha256"], "index_signatures_sha256": preflight["index_signatures_sha256"],
        "records": [changed(r, candidate_paths=[], reference_paths=[]).to_json() for r in records],
        "p_yes": {r.query_id: rows[r.query_id]["p_yes"] for r in records}})
    (folder / Guard.EVAL_ONLY_MARKER).write_text("CS419: evaluation-only dataset (PinPoint). Training on this data is prohibited.\n", encoding="utf-8")
    save(folder / "dataset-metadata.json", {
        "title": "CS419 embed LoRA PinPoint eval", "id": f"{OWNER}/{PINPOINT_DATASET}", "licenses": [{"name": "CC-BY-4.0"}],
        "subtitle": "Evaluation-only vectors and stored scores", "description": "Evaluation only. Never used for training or tuning."})
    return {"sample_sha256": sha(folder / SAMPLE), "megabytes": round(sum(p.stat().st_size for p in folder.iterdir()) / 1e6)}


def notebook(report: dict[str, object], sample_sha: str) -> Path:
    if sha(PEFT) != PEFT_SHA:
        raise ValueError("Unexpected PEFT wheel")
    code = ROOT / "kaggle"
    files = [code / name for name in ("embed_lora.py", "embed_lora_pinpoint.py", "embed_lora_plan.py", "lora_data.py", "lora_v10_plan.py", "lora_vision.py")]
    bundle, fingerprint = source_bundle((*files, ROOT / "configs/embed_lora.yaml", ROOT / "configs" / PIPELINE))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", "/working/embed_lora"))
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    folder = WORK / "notebook"
    write_notebook(folder, KERNEL, "CS419 Embed Query LoRA", [
        ("markdown", "purpose", "# Query-side LoRA for the Stage 1 embedder\nTrains on public CIR train data only. "
                                "Checkpoints are chosen on the 1,212 validation queries. "
                                "The locked choice, and the original model at the same depth as its control, "
                                "are then measured once on 1,000 PinPoint queries. That result never changes the choice."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nARCHIVE = {ARCHIVE!r}\nPACK_SHA = {report['archive_sha256']!r}\n"
                           f"SAMPLE = {SAMPLE!r}\nSAMPLE_SHA = {sample_sha!r}\n" + LOCATE),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "train", RUN),
        ("code", "pinpoint", MEASURE),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       dataset_sources=[f"{OWNER}/{slug}" for slug in (DATASET, PINPOINT_DATASET, "cs419-cir-train-val-v4", "cs419-embed-teacher-input", SUPPLEMENT_SLUG)],
       kernel_sources=[f"{OWNER}/{slug}" for slug in (INPUT_SLUG, V10_SLUG, GALLERY_SLUG)])
    path = folder / f"{KERNEL}.ipynb"
    if path.stat().st_size >= 1_000_000:
        raise ValueError("The notebook is too large for Kaggle")
    return path


if __name__ == "__main__":
    summary = pack()
    pinpoint = pinpoint_pack()
    path = notebook(summary, pinpoint["sample_sha256"])
    write_gallery(WORK / "mirror", OWNER, workers=32)
    print(json.dumps(summary | {"pinpoint": pinpoint}, indent=1), f"{path.stat().st_size / 1e3:.0f} KB")
