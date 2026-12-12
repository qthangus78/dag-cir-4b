"""Build a Kaggle notebook for CIRR val candidate review."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
import subprocess
import sys

from build_cir_hard_mining import OFFLINE_ENVIRONMENT
from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER,
    ROOT, SHARED, assemble_notebook, git,
)
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_s1_mining import load_cirr

SLUG = "cirr-val-s1-rerank-8b-450"
DEFAULT_OUTPUT = ROOT / "artifacts/kaggle/cirr-val-s1-rerank8b-450"
QUERY_COUNT = 450
SEED = 419
ENTRY = OFFLINE_ENVIRONMENT + """
import gc
import torch
from cir_s1_mining import load_cirr, run_s1, run_rerank

mount, = [p.parent.parent for p in Path('/kaggle/input').rglob('cap.rc2.val.json')
          if (p.parent.parent / 'image_splits/split.rc2.val.json').is_file()]
dataset, paths, data_id = load_cirr(mount, "val")
work = Path('/kaggle/working')
s1, rerank = work / 'cirr_s1', work / 'cirr_rerank'
s1.mkdir()
rerank.mkdir()
run_s1(CONFIG, dataset, paths, data_id, s1)
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
run_rerank({**CONFIG, "batch_size": CONFIG["rerank_batch_size"]}, dataset, paths, data_id, rerank, s1)
"""


def sample_cohort(annotations: list[dict], count: int, seed: int) -> list[tuple[int, str]]:
    groups = defaultdict(list)
    for annotation in annotations:
        groups[annotation["img_set"]["id"]].append(str(annotation["pairid"]))
    rng = Random(seed)
    return [(group, rng.choice(sorted(groups[group]))) for group in rng.sample(sorted(groups), count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    cirr = ROOT / "data/CIRR"
    dataset, _, data_id = load_cirr(cirr, "val")
    annotations = read_json(cirr / "captions/cap.rc2.val.json")
    cohort = sample_cohort(annotations, QUERY_COUNT, SEED)
    ids = [qid for _, qid in cohort]
    gallery_ids = {item.image_id for item in dataset.corpus}
    if (len(set(ids)) != QUERY_COUNT or not set(ids) <= dataset.target_hard.keys()
            or not set(dataset.target_hard.values()) <= gallery_ids):
        raise ValueError("CIRR val roster has duplicate IDs or missing official targets")
    if len(dataset.resolved_images) != len(dataset.corpus):
        raise ValueError("Local CIRR val gallery has missing images")

    commit = git("rev-parse", "HEAD")
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in MODULES}
    for name in SHARED:
        modules[name] = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT, encoding="utf-8")
    config = {
        "split": "val", "cirr_val_id": data_id, "query_ids": ids, "cohort_sha256": digest(cohort),
        "batch_size": 8, "rerank_batch_size": 20, "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain")), "source_snapshot": digest([modules, ENTRY]),
    }
    filename = f"{SLUG}.ipynb"
    out = args.output / "notebook"
    write_json(out / filename, assemble_notebook(config, modules, "# CIRR val candidate review\n", ENTRY))
    write_json(out / "kernel-metadata.json", {
        "id": f"{OWNER}/{SLUG}", "title": "CIRR Val S1 Rerank 8B 450",
        "code_file": filename, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "dataset_sources": ["anhngzv/cirr-cir"],
        "kernel_sources": [f"{OWNER}/{INPUT_SLUGS[phase]}" for phase in ("s1", "rerank")],
    })
    write_json(args.output / "roster.json", {
        **config, "seed": SEED, "val_query_count": len(annotations), "gallery_count": len(gallery_ids),
        "cohort": [{"img_set_id": group, "query_id": qid} for group, qid in cohort],
        "notebook_sha256": file_hash(out / filename), "train_eligible": False, "valid_for_submission": False,
    })
    print(f"Staged {len(ids)}/{len(annotations)} val queries and {len(gallery_ids)} gallery images.")


if __name__ == "__main__":
    main()
