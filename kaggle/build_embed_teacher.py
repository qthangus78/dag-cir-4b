"""Pack the new train queries and build the private Kaggle notebook that scores them with the 8B teacher.

    python kaggle/build_embed_teacher.py --owner <kaggle-account>

The script only writes local files. It uploads nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_cir_hard_mining import OFFLINE_ENVIRONMENT
from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER, SHARED, assemble_notebook, git, throughput_settings,
)
from cir_labels_core import digest, file_hash
from embed_teacher import check_manifest
from scripts.prepare_embed_train import (
    EXTERNAL, OUTPUT, PREVIOUS, Guard, evaluation_pixels, guard_images, held_out, read_json, write_json,
)

ARCHIVE = "embed_teacher_input.bin"
DATASET = "cs419-embed-teacher-input"
KERNEL = "cs419-embed-teacher-8b"
WORK = ROOT / "outputs/embed_teacher"


def member(image_id: str, path: Path) -> str:
    return f"images/{image_id.replace(':', '_')}{path.suffix.lower()}"


def fashion_gallery(ready: list[dict], photos: dict[str, dict]) -> dict[str, Path]:
    """Join the new photos with older FashionIQ train photos. Leave out evaluation photos and repeats."""
    evaluation_ids = held_out()[0]
    evaluation = evaluation_pixels()
    known = {f"fashioniq:{i}": (EXTERNAL / "fashion_bge" / item["path"], item["pixel_sha256"])
             for i, item in read_json(EXTERNAL / "fashion_bge/images.json").items()}
    addition = PREVIOUS[1]
    known.update({row["image_id"]: (addition / row["image_path"], row["metadata"]["pixel_sha256"])
                  for row in read_json(addition / "corpus_train.json")})
    known.update({i: (ROOT / item["path"], item["pixel_sha256"]) for i, item in photos.items() if i.startswith("fashioniq:")})
    targets = {i for q in ready if q["source"] == "FashionIQ" for i in q["positive_ids"]}
    gallery, seen = {}, set()
    for image_id in sorted(known, key=lambda i: (i not in targets, i)):
        path, pixels = known[image_id]
        if image_id in evaluation_ids or pixels in evaluation or pixels in seen or not path.is_file():
            continue
        seen.add(pixels)
        gallery[image_id] = path
    if not targets <= gallery.keys():
        raise ValueError("Two queries share one target photo")
    return gallery


def build(owner: str) -> None:
    for path in (OUTPUT, EXTERNAL / "fashion_bge", *PREVIOUS):
        Guard.assert_trainable("Embed teacher pack", path)
    ready, photos = read_json(OUTPUT / "ready.json"), read_json(OUTPUT / "images.json")
    gallery = fashion_gallery(ready, photos)
    files = dict(gallery)
    for query in ready:
        for image_id in (*query["reference_ids"], *query["positive_ids"], *query["hard_negative_ids"]):
            files.setdefault(image_id, ROOT / photos[image_id]["path"])
    guard_images("Embed teacher pack", files)
    names = {i: member(i, path) for i, path in files.items()}
    # FashionIQ first: its shortlist is ready right after S1, and MERIT needs no shortlist.
    queries = [{"query_id": q["query_id"], "source": q["source"], "split": "train", "modification_text": q["text"],
                **{k: q[k] for k in ("reference_ids", "positive_ids", "hard_negative_ids")}}
               for q in sorted(ready, key=lambda q: (q["source"] != "FashionIQ", q["rank"]))]
    manifest = {"queries": queries, "gallery_ids": sorted(gallery), "files": names}
    check_manifest(manifest, ["manifest.json", *names.values()], len(queries))

    upload, notebook = WORK / "dataset", WORK / "notebook"
    for folder in (upload, notebook):
        folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(upload / ARCHIVE, "w", compression=ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
        for image_id, path in sorted(files.items()):
            archive.write(path, names[image_id])
    fingerprint = file_hash(upload / ARCHIVE)
    write_json(upload / "dataset-metadata.json", {
        "title": "CS419 embed teacher input", "id": f"{owner}/{DATASET}", "licenses": [{"name": "other"}],
        "subtitle": "Private academic train photos and rewritten queries",
        "description": "MERIT and FashionIQ train photos for offline scoring in an academic course project. Original terms "
                       "apply. Sources: https://huggingface.co/datasets/WeiChow/merit and "
                       "https://github.com/XiaoxiaoGuo/fashion-iq"})

    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in (*MODULES, "embed_teacher.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    code = OFFLINE_ENVIRONMENT + "from embed_teacher import run\nrun(CONFIG)\n"
    pairs = sum(20 if q["source"] == "FashionIQ" else 1 + len(q["hard_negative_ids"]) for q in queries)
    config = {"archive": ARCHIVE, "archive_sha256": fingerprint, "query_count": len(queries), "batch_size": 16,
              "rerank_batch": 20, "throughput": throughput_settings(),
              "time_limit_seconds": 30000, "git_commit": git("rev-parse", "HEAD"),
              "git_dirty": bool(git("status", "--porcelain")), "source_snapshot": digest([modules, code])}
    document = assemble_notebook(config, modules, "# 8B teacher scores for the new embedder train queries", code)
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), KERNEL, "exec")
    (notebook / f"{KERNEL}.ipynb").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    write_json(notebook / "kernel-metadata.json", {
        "id": f"{owner}/{KERNEL}", "title": "CS419 Embed Teacher 8B", "code_file": f"{KERNEL}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "dataset_sources": [f"{owner}/{DATASET}"],
        "kernel_sources": [f"{OWNER}/{INPUT_SLUGS['s1']}", f"{OWNER}/{INPUT_SLUGS['rerank']}"]})
    write_json(WORK / "expected.json", {"archive_sha256": fingerprint, "queries": len(queries), "pairs": pairs,
                                        "gallery": len(gallery), "photos": len(files)})
    print(f"{len(queries)} queries, {pairs} pairs, {len(files)} photos, "
          f"{(upload / ARCHIVE).stat().st_size / 1e9:.2f} GB, sha256 {fingerprint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", default=OWNER, help="Kaggle account that will own the dataset and the notebook")
    build(parser.parse_args().owner)
