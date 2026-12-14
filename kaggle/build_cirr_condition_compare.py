"""Write the RTX notebook that compares holistic and per-condition verification on CIRR val.

The notebook mounts the pinned checkpoints and wheels of `cs419-shared-qwen-inputs`
(see kaggle/build_pinpoint_shared_qwen.py) and the public CIRR dataset, runs
kaggle/cirr_condition_compare.py with Internet off and writes metrics.json and
summary.md for every verifier variant. Results feed ADR 0009.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from build_pinpoint_shared_qwen import ACCELERATOR, COMPETITION, INPUT_SLUG, OWNER, write_notebook
from build_shared_qwen_benchmark import MODELS, PACKAGES, SETUP
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT

RUN_SLUG = "cs419-cirr-condition-compare"
CONFIG = "configs/shared_qwen_per_condition.yaml"
CIRR_DATASET = "anhngzv/cirr-cir"
OUTPUT = ROOT / "outputs/kaggle_pinpoint"
RUN = '''import runpy
import yaml

mounts = sorted(p.parent.parent for p in INPUT.rglob("cap.rc2.val.json")
                if (p.parent.parent / "image_splits/split.rc2.val.json").is_file())
if len(mounts) != 1:
    raise RuntimeError(f"Expected one complete CIRR mount, found {mounts}")
cfg = yaml.safe_load((CODE / CONFIG).read_text(encoding="utf-8"))
cfg["retriever"]["image_loader_workers"] = IMAGE_LOADER_WORKERS
cfg["reranker"].update(batch_size=RERANK_BATCH_SIZE, prefetch_batches=True)
runtime = runpy.run_path(str(CODE / "kaggle/cirr_condition_compare.py"))
runtime["run_compare"](mounts[0], Path("/kaggle/working/cirr_condition_compare"), cfg, {
    "source_sha256": SOURCE_SHA, "git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY, "config_path": CONFIG,
    "checkpoint_manifest_sha256": hashlib.sha256(inputs[0].read_bytes()).hexdigest(),
}, query_batch_size=QUERY_BATCH_SIZE, query_limit=QUERY_LIMIT)
'''


def write_run(directory: Path, owner: str, slug: str, *, query_limit: int | None, rerank_batch_size: int) -> Path:
    extra = (ROOT / "kaggle/cirr_condition_compare.py", ROOT / "kaggle/shared_qwen_benchmark.py", ROOT / CONFIG)
    payload, fingerprint = source_bundle(extra)
    settings = (f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\nCONFIG = {CONFIG!r}\n"
                f"QUERY_BATCH_SIZE = 32\nRERANK_BATCH_SIZE = {rerank_batch_size}\n"
                f"IMAGE_LOADER_WORKERS = 4\nQUERY_LIMIT = {query_limit!r}\n")
    return write_notebook(directory, owner, slug, slug.replace("-", " ").title(), [
        ("markdown", "title", "# CIRR val: holistic vs per-condition verifier\n\n"
         "One Stage 2 run with raw scores; every aggregation is replayed on the same candidates."),
        ("code", "settings", settings),
        ("code", "setup", SETUP),
        ("code", "pipeline-source", bootstrap(payload, fingerprint)),
        ("code", "run", RUN),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=[COMPETITION], dataset_sources=[CIRR_DATASET], kernel_sources=[f"{owner}/{INPUT_SLUG}"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default=OWNER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--slug", default=RUN_SLUG)
    parser.add_argument("--query-limit", type=int, help="Smoke test: only the first N val queries.")
    parser.add_argument("--rerank-batch-size", type=int, default=25)
    args = parser.parse_args(argv)
    print(write_run(args.output / args.slug, args.owner, args.slug, query_limit=args.query_limit,
                    rerank_batch_size=args.rerank_batch_size))


if __name__ == "__main__":
    main()
