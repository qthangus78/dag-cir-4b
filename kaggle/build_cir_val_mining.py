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
    ROOT, SHARED, assemble_notebook, git, throughput_settings,
)
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_s1_mining import load_cirr

SLUG = "cirr-val-s1-rerank-8b-450"
BENCHMARK = "cirr-val-s1-rerank-8b-speed"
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
source = s1
if CONFIG.get("s1_manifest_sha256"):
    source, = [p.parent for p in Path('/kaggle/input').rglob("cirr_s1/s1_top20.jsonl")]
run_rerank({**CONFIG, "batch_size": CONFIG["rerank_batch_size"]}, dataset, paths, data_id, rerank, source)
if source != s1:
    from cir_s1_mining import compare_replay
    compare_replay(source, s1, rerank, CONFIG["baseline_sha256"])
"""


def sample_cohort(annotations: list[dict], count: int, seed: int) -> list[tuple[int, str]]:
    groups = defaultdict(list)
    for annotation in annotations:
        groups[annotation["img_set"]["id"]].append(str(annotation["pairid"]))
    rng = Random(seed)
    return [(group, rng.choice(sorted(groups[group]))) for group in rng.sample(sorted(groups), count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--benchmark", action="store_true", help="Reuse the frozen val index and replay the original Top 20")
    args = parser.parse_args()
    slug = BENCHMARK if args.benchmark else SLUG
    if args.output is None:
        args.output = ROOT / "outputs" / BENCHMARK if args.benchmark else DEFAULT_OUTPUT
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
    sources = [f"{OWNER}/{INPUT_SLUGS[phase]}" for phase in ("s1", "rerank")]
    if args.benchmark:
        sources.append(f"{OWNER}/{SLUG}")
        config.update(throughput=throughput_settings(),
                      s1_manifest_sha256="572995da27bfee3accc2722e02b05f4d5ce6d42a9bfb8e0aa818b0074486607f",
                      baseline_sha256="a54beaa8e2c8dbb16099cb87ec0ff6b968b292992862e86e52bca98ef1e242f6",
                      frozen_gallery={
                          "gallery.faiss": "40a43430a3acd328df858614b9ea73c6d9962225a22c8a0eea3a22fed0f42c91",
                          "index_metadata.json": "1e9bce85e5bf62da8893f30990e431e2c26a82deed9544eaa97ab812fee693a9",
                          "embeddings.npy": "3e55c9540b0f72d97ae9eb3ff1c2c6218deb8a83d04819c2e8ef27f06c940bb0",
                      })
    filename = f"{slug}.ipynb"
    out = args.output / "notebook"
    write_json(out / filename, assemble_notebook(config, modules, "# CIRR val candidate review\n", ENTRY))
    write_json(out / "kernel-metadata.json", {
        "id": f"{OWNER}/{slug}", "title": "CIRR Val S1 Rerank 8B Speed" if args.benchmark else "CIRR Val S1 Rerank 8B 450",
        "code_file": filename, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "dataset_sources": ["anhngzv/cirr-cir"],
        "kernel_sources": sources,
    })
    write_json(args.output / "roster.json", {
        **config, "seed": SEED, "val_query_count": len(annotations), "gallery_count": len(gallery_ids),
        "cohort": [{"img_set_id": group, "query_id": qid} for group, qid in cohort],
        "notebook_sha256": file_hash(out / filename), "train_eligible": False, "valid_for_submission": False,
    })
    print(f"Staged {len(ids)}/{len(annotations)} val queries and {len(gallery_ids)} gallery images.")


if __name__ == "__main__":
    main()
