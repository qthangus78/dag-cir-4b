"""Reproduce the archived 23,347-image external review on data/cirr_augmented."""
from __future__ import annotations

import argparse
import sys
from typing import Any
from zipfile import ZipFile

from cir_labels_core import digest, file_hash, read_json, write_json
from cir_notebook import ROOT

sys.path.insert(0, str(ROOT))
from src.data.schemas import DatasetSplitGuard

OUT = ROOT / "artifacts/kaggle/external-cir"
DATA = ROOT / "data/external_cir"
MERGED = ROOT / "data/cirr_augmented"
DATASET = "thngtrnnhquc/external-cir-review-inputs"
SOURCES = (("fashion_bge", "val", "fashioniq"), ("merit", "test", "merit"),
           ("merit_shoes", "val", "merit"))


def stage() -> None:
    from scripts.merge_external_cir_train import pixel_hash

    DatasetSplitGuard.assert_trainable("augmented train", MERGED)
    for name, _, _ in SOURCES:
        DatasetSplitGuard.assert_trainable(name, DATA / name)
    corpus = read_json(MERGED / "corpus_train.json")
    queries = [dict(q, split="train", pool="train") for q in read_json(MERGED / "queries_train.json")
               if q["source"] != "CIRR"]
    pools = {"train": [r["image_id"] for r in corpus]}
    paths = {r["image_id"]: (MERGED / r["image_path"]).resolve() for r in corpus
             if r["metadata"]["source"] != "CIRR"}
    for q in queries:
        for iid, path in zip(q["reference_ids"], q.pop("reference_paths", [])):
            paths.setdefault(iid, (MERGED / path).resolve())
    DatasetSplitGuard.assert_no_eval_overlap("augmented train", set(paths) | set(pools["train"]))
    train = set(paths)
    expected = {}
    for name, split, namespace in SOURCES:
        root = DATA / name
        fashion = name == "fashion_bge"
        images = read_json(root / ("images.json" if fashion else f"{split}_images.json"))
        for record in images.values():
            expected[(root / record["path"]).resolve()] = record["pixel_sha256"]
        if not fashion:
            for record in read_json(root / "train_images.json").values():
                expected[(root / record["path"]).resolve()] = record["pixel_sha256"]

        def resolve(raw: str) -> str:
            row = images[raw]
            iid = namespace + ":" + row.get("canonical_id", raw)
            path = (root / row["path"]).resolve()
            if expected[paths.setdefault(iid, path)] != row["pixel_sha256"]:
                raise ValueError(f"Conflicting alias {iid}")
            return iid

        gallery = read_json(root / ("shared_gallery.json" if fashion else f"{split}_gallery.json"))
        pools[name] = [resolve(i) for i in gallery]
        for row in read_json(root / f"{split}_queries.json"):
            refs = list(map(resolve, row["reference_ids"]))
            pos = list(map(resolve, row.get("gallery_positive_ids", row["positive_ids"])))
            neg = list(map(resolve, row.get("gallery_hard_negative_ids", row["hard_negative_ids"])))
            queries.append(dict(query_id=row["query_id"], base_query_id=row["query_id"], pool=name,
                                split="val", original_split=row["original_split"], source=row["source"],
                                source_manifest=name, category=row["category"], pair_id=row["pair_id"],
                                reference_ids=refs, positive_ids=pos, hard_negative_ids=neg,
                                modification_text=row["caption"]))

    if ([len(g) for g in pools.values()] != [23347, 4120, 284, 68] or len(train) != 8439
            or len(queries) != 1995 or len({q["query_id"] for q in queries}) != len(queries)
            or len({q["query_id"] for q in queries if q["split"] == "train"}) != 1735):
        raise ValueError("Unexpected external cohort")
    for q in queries:
        if (not q["reference_ids"] or not q["positive_ids"] or not q["modification_text"]
                or not set(q["reference_ids"]) <= paths.keys()
                or not set(q["positive_ids"] + q["hard_negative_ids"]) <= set(pools[q["pool"]])
                or (q["original_split"] == "train") != (q["split"] == "train")):
            raise ValueError(q["query_id"])
    for pool, ids in pools.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate gallery ID in {pool}")
    if {expected[paths[i]] for i in train} & {expected[paths[i]] for i in paths.keys() - train}:
        raise ValueError("External evaluation images overlap training")
    folder = OUT / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    with ZipFile(folder / "external_images.zip", "w") as archive:
        for iid, path in sorted(paths.items()):
            if not any(path.is_relative_to((DATA / name / "images").resolve()) for name, _, _ in SOURCES):
                raise ValueError(f"Invalid source path: {path}")
            if pixel_hash(path) != expected[path]:
                raise ValueError(f"Changed pixels for {iid}")
            relative = path.relative_to(DATA).as_posix()
            files[iid] = [relative, file_hash(path)]
            archive.write(path, relative)
    manifest = dict(pools=pools, queries=queries, images=files,
                    train_eligible=False, valid_for_submission=False)
    write_json(folder / "external_cir.json", manifest)
    write_json(folder / "dataset-metadata.json", {
        "title": "External CIR Review Inputs", "id": DATASET, "licenses": [{"name": "other"}],
        "description": "Private academic review only. FashionIQ (CDLA), M-FashionIQ and MERIT (Apache-2.0).",
    })
    print(len(files), "images,", len(queries), "queries,", digest(manifest))


def build(job: str) -> None:
    from build_cir_s1_mining_notebooks import (
        ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER, S1_SLUG, SHARED, assemble_notebook, git,
        throughput_settings,
    )
    from build_cir_hard_mining import OFFLINE_ENVIRONMENT
    from build_shared_qwen_benchmark import INPUT_SLUG, MODELS, PACKAGES, SETUP
    import yaml

    config: dict[str, Any] = {
        "data_sha256": digest(read_json(OUT / "dataset/external_cir.json")),
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
    }
    frozen = ROOT / "artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1"
    config["cirr_train_id"] = read_json(frozen / "manifest.json")["cirr_train_id"]
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf8") for name in (*MODULES, "external_cir.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf8") for name in SHARED})
    if job == "embed":
        slug, title = "external-cir-qwen-2b", "External CIR Qwen 2B"
        sources = [INPUT_SLUG]
        modules["src/models/shared_qwen.py"] = (ROOT / "src/models/shared_qwen.py").read_text(encoding="utf8")
        cfg = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_text())["retriever"]
        cfg.update(dtype="bfloat16", image_loader_workers=4)
        meta = read_json(ROOT / "artifacts/cirr_train_shared_qwen_index/index_metadata.json")
        config.update(image_batch=64, signature=meta["indexing_stats"]["backbone_model"], retriever=cfg)
        entry = (f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\n" + SETUP
                 + "\nfrom external_cir import embed\nembed(CONFIG, CONFIG['retriever'])\n")
    else:
        slug, title = "external-cir-s1-rerank-8b", "External CIR S1 Rerank 8B"
        sources = [INPUT_SLUGS["s1"], INPUT_SLUGS["rerank"], S1_SLUG]
        modules["external_mining.py"] = (ROOT / "kaggle/external_mining.py").read_text(encoding="utf8")
        config.update(batch_size=12, rerank_batch=10, throughput=throughput_settings(), frozen={
            name: file_hash(frozen / "gallery_index" / name) for name in ("gallery.faiss", "index_metadata.json")
        })
        entry = OFFLINE_ENVIRONMENT + "\nfrom external_mining import run\nrun(CONFIG)\n"
    config["source_sha256"] = digest([modules, entry])
    notebook = assemble_notebook(config, modules, f"# {title} — offline review only\n", entry)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    write_json(OUT / job / f"{slug}.ipynb", notebook)
    write_json(OUT / job / "kernel-metadata.json", {
        "id": f"{OWNER}/{slug}", "title": title, "code_file": f"{slug}.ipynb", "kernel_type": "notebook",
        "language": "python", "is_private": True, "enable_internet": False, "enable_gpu": True, "enable_tpu": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "dataset_sources": [DATASET, "anhngzv/cirr-cir"],
        "competition_sources": [COMPETITION],
        "kernel_sources": [f"{OWNER}/{source}" for source in sources],
    })
    write_json(OUT / f"{job}.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--job", choices=("embed", "mine"))
    args = parser.parse_args()
    if args.stage:
        stage()
    if args.job:
        build(args.job)
