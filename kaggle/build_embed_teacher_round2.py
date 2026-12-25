"""Pack the train queries and build the private notebook of the second 8B pass. See embed_teacher_round2.py.

    python kaggle/build_embed_teacher_round2.py --owner <kaggle-account>

The photos are already in three private datasets of that account, so the pack only holds text, IDs and
earlier scores. The script only writes local files. It uploads nothing.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import numpy as np
import yaml

from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER, SHARED, assemble_notebook, git,
)
from cir_labels_core import digest, file_hash
from embed_teacher import SCORES as FIRST_SCORES, read_scores
from embed_teacher_round2 import BASE, choose_queries, check_manifest, plan, stable
from scripts.prepare_embed_train import DATA, OUTPUT as EXPANSION, PREVIOUS, RULES, Guard, guard_images, read_json, write_json

TARGET = DATA / "embed_train_v1"
FIRST = ROOT / "outputs/embed_teacher"
INDEX = ROOT / "artifacts/cirr_train_shared_qwen_index"
WORK = ROOT / "outputs/embed_teacher_round2"
ARCHIVE = "embed_teacher_round2.bin"
DATASET = "cs419-embed-teacher-round2"
KERNEL = "cs419-embed-teacher-8b-round-2"
MOUNTED = ("cs419-cir-train-val-v4", "cs419-embed-teacher-input", "cs419-fashioniq-500-core2b-supplement")
EXTRA_MODULES = ("src/models/shared_qwen.py", "src/data/query_normalizer.py")
ENTRY = """import time
STARTED = time.monotonic()
from cir_s1_mining import require_rtx_pro_6000
require_rtx_pro_6000()
from embed_teacher_round2 import INPUT, find_inputs, install, run
inputs = find_inputs(INPUT, CONFIG["archive"])
print({k: str(v) for k, v in inputs.items()}, flush=True)
install(inputs["wheels"])
run(CONFIG, inputs, STARTED)
"""


def photo_locations(first_files: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Where each train photo sits in the datasets that are already on Kaggle."""
    supplement = PREVIOUS[1].relative_to(ROOT).as_posix()
    places: dict[str, tuple[str, str]] = {}
    for pack, folder in zip(("base", "supplement"), PREVIOUS, strict=True):
        found = [(row["image_id"], row["image_path"]) for row in read_json(folder / "corpus_train.json")]
        found += [pair for q in read_json(folder / "queries_train.json")
                  for pair in zip(q["reference_ids"], q.get("reference_paths", []))]
        for image_id, path in found:
            if pack == "base":
                if not path.startswith("../"):
                    raise ValueError(f"Unexpected photo path: {path}")
                places.setdefault(image_id, (pack, path[3:]))
            elif not path.startswith("../"):  # The supplement only packs its own photos.
                places.setdefault(image_id, (pack, f"{supplement}/{path}"))
    for image_id, name in first_files.items():
        places.setdefault(image_id, ("round1", name))
    return places


def spare_queries(known: set[str], first: dict[str, dict]) -> list[dict[str, Any]]:
    """New queries with a trusted target that only lack a safe negative. This pass can find one for them."""
    rows = []
    for q in read_json(EXPANSION / "ready.json"):
        scored = dict(zip(first[q["query_id"]]["candidate_ids"], first[q["query_id"]]["scores"], strict=True))
        if q["query_id"] in known or max(scored[i] for i in q["positive_ids"]) < RULES["positives"]["min_target_score"]:
            continue
        rows.append({"query_id": q["query_id"], "source": q["source"], "reference_ids": q["reference_ids"], "positive_ids": q["positive_ids"],
                     "hard_negative_ids": q["hard_negative_ids"], "modification_text": q["text"], "teacher_ids": list(scored),
                     "teacher_scores": list(scored.values())})
    return rows


def build(owner: str) -> None:
    for path in (TARGET, FIRST, EXPANSION, INDEX, *PREVIOUS):
        Guard.assert_trainable("Embed teacher round 2", path)
    if read_json(TARGET / "summary.json")["stage"] != "final":
        raise ValueError("Pick the train images of the first pass before this one")
    train = read_json(TARGET / "queries_train.json")
    first = read_scores(FIRST / "output/embed_teacher" / FIRST_SCORES)
    spare = spare_queries({q["query_id"] for q in train}, first)
    labelled = [*train, *spare]
    first_files = json.loads(ZipFile(FIRST / "dataset/embed_teacher_input.bin").read("manifest.json"))["files"]
    places = photo_locations(first_files)
    allowed = {r["image_id"] for r in read_json(TARGET / "corpus_train.json")}
    gallery = sorted(allowed | {i for q in spare for i in q["positive_ids"]})
    queries = [{"query_id": q["query_id"], "source": q["source"], "split": "train", "modification_text": q["modification_text"],
                "reference_ids": q["reference_ids"], "positive_ids": q["positive_ids"],
                "released_ids": q["hard_negative_ids"] if q["source"] == "MERIT" else [], "scored_ids": q["teacher_ids"]}
               for q in labelled]
    used = set(gallery) | {i for q in queries for k in ("reference_ids", "released_ids") for i in q[k]}
    if lost := sorted(used - places.keys()):
        raise ValueError(f"{len(lost)} photos are not on Kaggle, first {lost[:3]}")
    guard_images("Embed teacher round 2", used)

    # Stored vectors and scores, so the notebook can prove that it reproduces the earlier models.
    ids, vectors = read_json(INDEX / "index_metadata.json")["image_ids"], np.load(INDEX / "embeddings.npy", mmap_mode="r")
    rows = [n for n in range(0, len(ids), len(ids) // 40) if ids[n] in allowed][:16]
    check_vectors = {ids[n]: base64.b64encode(np.asarray(vectors[n], dtype=np.float16).tobytes()).decode() for n in rows}
    check_scores = []
    for source in ("CIRR", "MERIT", "FashionIQ", "M-FashionIQ"):
        pool = [q for q in train if q["source"] == source and q["origin"] != EXPANSION.name
                and len([i for i in q["teacher_ids"] if i in used]) >= 6]
        for q in sorted(pool, key=lambda q: stable(q["query_id"]))[:4]:
            known = [(i, s) for i, s in zip(q["teacher_ids"], q["teacher_scores"], strict=True) if i in used][:6]
            check_scores.append({"query_id": q["query_id"], "candidate_ids": [i for i, _ in known], "scores": [s for _, s in known]})
    manifest = {"queries": queries, "gallery_ids": gallery, "files": {i: places[i] for i in sorted(used)},
                "check_vectors": check_vectors, "check_scores": check_scores}
    check_manifest(manifest, len(queries))

    upload, notebook = WORK / "dataset", WORK / "notebook"
    for folder in (upload, notebook):
        folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(upload / ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    write_json(upload / "dataset-metadata.json", {
        "title": "CS419 embed teacher round 2", "id": f"{owner}/{DATASET}", "licenses": [{"name": "other"}],
        "subtitle": "Private academic train queries and photo identifiers",
        "description": "Query text, photo identifiers and earlier scores of CIRR, FashionIQ, M-FashionIQ and MERIT train data, for "
                       "offline scoring in an academic course project. Original terms apply."})
    settings = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_bytes())["retriever"]
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in (*MODULES, "embed_teacher_round2.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in (*SHARED, *EXTRA_MODULES)})
    config = {"archive": ARCHIVE, "archive_sha256": file_hash(upload / ARCHIVE), "query_count": len(queries),
              "retriever": {k: v for k, v in settings.items() if k != "dag_head"}, "embed_batch": 32, "rerank_batch": 20,
              "cirr_quota": 3700, "solved_by_text": 10, "near": 3, "far": 5, "min_cosine": 0.98, "max_score_gap": 0.03,
              "time_limit_seconds": 14100, "queries_sha256": file_hash(TARGET / "queries_train.json"),
              "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
              "source_snapshot": digest([modules, ENTRY])}
    document = assemble_notebook(config, modules, "# Second 8B teacher pass for the embedder train queries", ENTRY)
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), KERNEL, "exec")
    (notebook / f"{KERNEL}.ipynb").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    write_json(notebook / "kernel-metadata.json", {
        "id": f"{owner}/{KERNEL}", "title": "CS419 Embed Teacher 8B Round 2", "code_file": f"{KERNEL}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "dataset_sources": [f"{owner}/{slug}" for slug in (DATASET, *MOUNTED)],
        "kernel_sources": [f"{OWNER}/{INPUT_SLUGS['rerank']}", f"{OWNER}/cirr-shared-qwen-benchmark-inputs"]})
    nothing = {q["query_id"]: {"text_rank": 999, "nearest": []} for q in queries}
    fill = plan(choose_queries(queries, nothing, config["cirr_quota"], config["solved_by_text"]), nothing, config["near"], config["far"])
    summary = {"archive_sha256": config["archive_sha256"], "queries": len(queries), "spare_queries": len(spare), "gallery": len(gallery),
               "photos": len(used), "fill_pairs": sum(len(ids) for _, _, ids in fill), "queries_sha256": config["queries_sha256"]}
    write_json(WORK / "expected.json", summary)
    print(json.dumps(summary, indent=1), f"{(upload / ARCHIVE).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", default=OWNER, help="Kaggle account that owns the datasets and the notebook")
    build(parser.parse_args().owner)
