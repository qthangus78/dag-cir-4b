"""Stage S1 and reranker mining on fresh CIRR train queries."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import sys
from zipfile import ZipFile

from build_cir_candidate_judge import MINING, MINING_HASH
from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, ENVIRONMENT, INPUT_SLUGS, MODULES, OWNER,
    ROOT, SHARED, assemble_notebook, git, throughput_settings,
)
from cir_labels_core import digest, file_hash, write_json
from cir_s1_mining import load_train

OFFLINE_ENVIRONMENT = ENVIRONMENT[:ENVIRONMENT.index("from cir_s1_mining import run")].replace(
    "len(wheelhouses) != 1", "not wheelhouses",
).replace(
    "'--find-links', str(wheelhouses[0]),", "*[arg for path in wheelhouses for arg in ('--find-links', str(path))],",
)
ENTRY = OFFLINE_ENVIRONMENT + """
import gc
import torch
from cir_s1_mining import load_train, run_s1, run_rerank
mount, = [p.parent.parent for p in Path('/kaggle/input').rglob('cap.rc2.train.json')
          if (p.parent.parent / 'image_splits/split.rc2.train.json').is_file()]
dataset, paths, data_id = load_train(mount)
work = Path('/kaggle/working')
s1, rerank = work / 'cirr_s1', work / 'cirr_rerank'
s1.mkdir()
rerank.mkdir()
run_s1(CONFIG, dataset, paths, data_id, s1)
gc.collect()
torch.cuda.empty_cache()
run_rerank(CONFIG, dataset, paths, data_id, rerank, s1)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-size", type=int, default=1680)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    cirr = ROOT / "data/CIRR"
    _, _, data_id = load_train(cirr)
    if file_hash(MINING) != MINING_HASH:
        raise ValueError("Original cohort checksum differs")
    with ZipFile(MINING) as archive:
        original = list(map(json.loads, archive.read("queries.jsonl").splitlines()))
    excluded = {row["original_query_id"] for row in original}
    if len(excluded) != 1200:
        raise ValueError("Expected 1,200 distinct original queries")
    annotations = json.loads((cirr / "captions/cap.rc2.train.json").read_bytes())
    groups = defaultdict(list)
    for row in annotations:
        groups[row["img_set"]["id"]].append(str(row["pairid"]))
    rng = Random(419)
    # Reserve original groups as well as query IDs to limit correlated samples.
    eligible = [rng.choice(ids) for ids in groups.values() if excluded.isdisjoint(ids)]
    ids = rng.sample(sorted(eligible), args.pool_size)
    index = ROOT / "artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/gallery_index"
    frozen = {name: file_hash(index / name) for name in ("gallery.faiss", "index_metadata.json")}
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in MODULES}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    slug = "cirr-hard-mining-s1-rerank8b"
    filename = f"{slug}.ipynb"
    config = {
        "query_ids": ids, "cirr_train_id": data_id, "cohort_sha256": digest(ids),
        "throughput": throughput_settings(),
        "frozen_gallery": frozen, "batch_size": 8, "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")), "source_snapshot": digest([modules, ENTRY]),
    }
    write_json(args.output / filename, assemble_notebook(config, modules, "# CIRR train hard query mining\n", ENTRY))
    write_json(args.output / "kernel-metadata.json", {
        "id": f"{OWNER}/{slug}", "title": "CIRR Hard Mining S1 Rerank8B",
        "code_file": filename, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "dataset_sources": ["anhngzv/cirr-cir"],
        "kernel_sources": [f"{OWNER}/{INPUT_SLUGS['s1']}", f"{OWNER}/{INPUT_SLUGS['rerank']}",
                           f"{OWNER}/cirr-bge-vl-mllm-s1-1200"],
    })
    write_json(args.output.parent / "mining-roster.json", config)
    print(f"Staged {len(ids)} fresh train queries in unique img_sets for S1 followed by 8B.")


if __name__ == "__main__":
    main()
