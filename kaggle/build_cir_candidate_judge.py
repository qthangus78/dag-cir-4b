"""Build or resume the locked Source-ID Top 8 notebooks for Kaggle."""
from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile
import zlib

from cir_candidate_runtime import FLAGS
from cir_candidate_sources import source_options, verify_sources
from cir_candidate_top8 import DIRECT_TOKENS
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_notebook import BOOTSTRAP, DOCKER_IMAGE, ROOT, notebook_document

ARTIFACTS = ROOT / "artifacts/kaggle"
HISTORY = ARTIFACTS / "cirr-candidate-judge"
MINING = ARTIFACTS / "cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip"
MINING_HASH = "a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31"
BASELINE = HISTORY / "shared-graph-v4-output/cirr_candidate_judge/dbd21d0dbbadde4e/cirr-candidate-judge-pilot.zip"
COHORT = HISTORY / "judge-cohort.json"
METADATA = ("captions/cap.rc2.train.json", "image_splits/split.rc2.train.json")

SLUG = "cirr-judge-32b-sources-top8-direct"
QWEN = "qwen-lm/qwen-3-vl/Transformers/32b-instruct/1"
ACCELERATOR = "NvidiaRtxPro6000"
ACCOUNTS = (("thang", "thngtrnnhquc"), ("phuc", "ducphuc16"))
SHARDS_PER_ACCOUNT = 5
MODULES = (
    "cir_candidate_generation.py", "cir_candidate_judge.py", "cir_candidate_runtime.py",
    "cir_candidate_sources.py", "cir_candidate_top8.py", "cir_labels_core.py", "cir_labels_runtime.py",
)
SHARED = ("src/__init__.py", "src/data/__init__.py", "src/data/schemas.py",
          "src/models/__init__.py", "src/models/param_auditor.py")
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from cir_candidate_top8 import run
run(CONFIG)
"""



def pilot_graphs(path: Path, cohort_hash: str, seed: int) -> dict:
    """Extract the approved graph quotes from the paired pilot's locked query subset."""
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))

        def verified(name: str) -> bytes:
            data = archive.read(name)
            if sha256(data).hexdigest() != manifest["artifact_hashes"][name]:
                raise ValueError(f"Baseline artifact checksum mismatch: {name}")
            return data

        config = json.loads(verified("run_config.json"))
        if (config["cohort_sha256"] != cohort_hash or config["seed"] != seed
                or config["run_id"] != manifest["run_id"] or manifest["pair_count"] != 662
                or any(manifest.get(flag) is not value for flag, value in FLAGS.items())):
            raise ValueError("Baseline must be the offline v4 run on the original locked cohort")
        proposals = [json.loads(line) for line in verified("proposals.jsonl").splitlines()]
        calls = [json.loads(line) for line in verified("calls.jsonl").splitlines()]
        first = [row for row in calls if row["variant"] == "main"]
        graphs = [json.loads(line) for line in verified("graphs.jsonl").splitlines()]

    pairs = {row["pair_id"]: row for row in proposals}
    if len(pairs) != 662 or len(proposals) != 662 or len(first) != 662 or {row["pair_id"] for row in first} != pairs.keys():
        raise ValueError("Baseline pair and first-call IDs do not agree")
    eligible = sorted({pairs[row["pair_id"]]["query_id"] for row in first if row["error"] is not None})
    if not eligible:
        raise ValueError("Baseline has no queries with first-pass errors")
    selected = set(random.Random(seed).sample(eligible, (len(eligible) + 1) // 2))
    return {row["base_query_id"]: row for row in graphs
            if row["status"] == "approved" and row["base_query_id"] in selected}


def load_cohort(cirr: Path, mining: Path, prior: dict) -> tuple[list[dict], dict]:
    sys.path.insert(0, str(ROOT))
    from src.data.schemas import DatasetSplitGuard

    DatasetSplitGuard.assert_trainable("CIRR", cirr)
    source_hashes = {name: file_hash(cirr / name) for name in METADATA}
    data_id = digest(list(source_hashes.values()))
    mining_hash = file_hash(mining)
    if (source_hashes != prior["source_hashes"] or data_id != prior["cirr_train_id"]
            or mining_hash != prior["mining_sha256"] or mining_hash != MINING_HASH):
        raise ValueError("Top-eight inputs differ from the locked sourced pilot inputs")
    paths = read_json(cirr / METADATA[1])
    DatasetSplitGuard.assert_no_eval_overlap("CIRR", paths)
    annotations = {f'cirr:train:{row["pairid"]}': row for row in read_json(cirr / METADATA[0])}
    with ZipFile(mining) as archive:
        queries = [json.loads(line) for line in archive.read("queries.jsonl").splitlines()]
        items = [json.loads(line) for line in archive.read("candidates.jsonl").splitlines()]
    shortlists = defaultdict(list)
    for item in items:
        qid, image_id = item["base_query_id"], item["image_id"]
        is_anchor = image_id == annotations[qid]["target_hard"]
        if ((item["split"], item["source"], item["image_path"], item["is_official_anchor"])
                != ("train", "cirr", paths[image_id], is_anchor)):
            raise ValueError(f"Candidate has inconsistent CIRR provenance: {qid} {image_id}")
        shortlists[qid].append({
            **{key: item[key] for key in ("image_id", "selection_slot", "selection_branch", "rerank_rank",
                                          "rerank_score", "s1_rank", "s1_score")},
            "base_query_id": qid, "source": "cirr", "split": "train", "is_official_anchor": is_anchor,
        })
    if len(queries) != 1200 or len(items) != 9600 or len(shortlists) != 1200 or shortlists.keys() != {
        row["base_query_id"] for row in queries
    }:
        raise ValueError("Expected 1,200 queries and their 9,600 locked top-eight candidates")
    cohort = []
    for query in queries:
        qid = query["base_query_id"]
        annotation = annotations[qid]
        reference, = query["reference_ids"]
        modification, anchor = query["modification_text"], query["anchor_positive"]
        if ((query["split"], query["source"], query["reference_paths"], reference, modification, anchor)
                != ("train", "cirr", [paths[reference]], annotation["reference"], annotation["caption"],
                    annotation["target_hard"])):
            raise ValueError(f"Query has inconsistent CIRR provenance: {qid}")
        candidates = sorted(shortlists[qid], key=lambda item: item["selection_slot"])
        ids = {item["image_id"] for item in candidates}
        if (len(candidates) != 8 or len(ids) != 8 or reference in ids
                or Counter(item["selection_branch"] for item in candidates) != {"reranker": 6, "s1_top10": 2}
                or [item["selection_slot"] for item in candidates] != list(range(1, 9))):
            raise ValueError(f"Invalid 6+2 shortlist for {qid}")
        cohort.append({"base_query_id": qid, "img_set_id": annotation["img_set"]["id"], "reference_id": reference,
                       "modification": modification, "anchor_id": anchor, "candidates": candidates})
    random.Random(419).shuffle(cohort)
    return cohort, {"seed": prior["seed"], "source_hashes": source_hashes, "cirr_train_id": data_id,
                    "mining_sha256": mining_hash, **FLAGS}


def write_bundle(folder: Path, owner: str, slug: str, title: str, config: dict, modules: dict,
                 *, entry: str = ENTRY, model_sources: tuple[str, ...] = (QWEN,)) -> None:
    code_file = f"{slug}.ipynb"
    packed = {"config": {**config, "implementation": digest([modules, entry])}, "modules": modules}
    payload = b64encode(zlib.compress(json.dumps(packed, ensure_ascii=False).encode(), level=9)).decode("ascii")
    unpack = (
        "import base64, json, zlib\n"
        f"bundle = json.loads(zlib.decompress(base64.b64decode({payload!r})))\n"
        "CONFIG = bundle['config']\n"
        "for filename, source in bundle['modules'].items():\n"
        "    write_module(filename, source)\n"
    )
    write_json(folder / code_file, notebook_document([
        ("markdown", "title", f"# {title}\n"),
        ("code", "bootstrap", BOOTSTRAP),
        ("code", "unpack", unpack),
        ("code", "run", entry),
    ]))
    write_json(folder / "kernel-metadata.json", {
        "id": f"{owner}/{slug}", "title": title, "code_file": code_file, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "docker_image": DOCKER_IMAGE, "model_sources": list(model_sources), "kernel_sources": [],
        "dataset_sources": ["anhngzv/cirr-cir"], "machine_shape": ACCELERATOR,
        "competition_sources": ["generalist-gaming-agent"],
    })


def build(args: argparse.Namespace, output: Path) -> None:
    cohort, metadata = load_cohort(args.cirr, args.mining, read_json(args.cohort))
    graphs = pilot_graphs(args.baseline, file_hash(args.cohort), metadata["seed"])
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in MODULES}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    plan = []
    middle = len(cohort) // 2
    for (account, owner), cases in zip(ACCOUNTS, (cohort[:middle], cohort[middle:]), strict=True):
        groups = defaultdict(list)
        for case in cases:
            groups[case["img_set_id"]].append(case)
        if any(len(group) > SHARDS_PER_ACCOUNT for group in groups.values()):
            raise ValueError("An image group cannot fit in the planned distinct-group notebooks")
        grouped = [case for group in groups.values() for case in group]
        for index in range(SHARDS_PER_ACCOUNT):
            selected = grouped[index::SHARDS_PER_ACCOUNT]
            name = f"{account}-{index + 1:02d}"
            slug = f"{SLUG}-{name}"
            folder = output / account / name
            sources = {}
            for case in selected:
                qid, text = case["base_query_id"], case["modification"]
                sources[qid] = source_options(qid, text, graphs.get(qid))
                verify_sources(qid, text, sources[qid])
            config = {
                **metadata, "cohort": selected, "cohort_size": len(selected), "judge_sources": sources,
                "baseline_sha256": file_hash(args.baseline), "qwen": QWEN, "backend": "transformers",
                "main_batch_size": 8, "main_tokens": 900, "direct_tokens": DIRECT_TOKENS, "image_edge": 672,
                "anchor_cap": 0, "retry_oom": False, "image_cache_size": 128,
                "git_commit": git_commit, "git_dirty": git_dirty,
            }
            title = f"CIRR Judge 32B Sources Top8 Direct {account.title()} {index + 1:02d}"
            write_bundle(folder, owner, slug, title, config, modules)
            plan.append({"id": f"{owner}/{slug}", "path": folder.relative_to(output).as_posix(),
                         "query_count": len(selected), "pair_count": 8 * len(selected),
                         "query_ids": [case["base_query_id"] for case in selected]})
    planned_queries = [query for shard in plan for query in shard["query_ids"]]
    if len(planned_queries) != 1200 or len(set(planned_queries)) != 1200 or sum(s["pair_count"] for s in plan) != 9600:
        raise ValueError("The build does not cover the 1,200 locked queries and 9,600 shortlist pairs")
    write_json(output / "shards.json", {**metadata, "query_count": 1200, "pair_count": 9600,
                                        "timeout_seconds": 21600, "accelerator": ACCELERATOR,
                                        "max_concurrent_by_owner": {"thngtrnnhquc": 1, "ducphuc16": 2}, "shards": plan})
    print(f"Built {len(plan)} notebooks for 1,200 queries and 9,600 pairs in {output}")


def stage_resume(source: Path, output: Path, datasets: list[str]) -> None:
    metadata = read_json(source / "kernel-metadata.json")
    id_pattern = rf"(?:thngtrnnhquc/{SLUG}-thang|ducphuc16/{SLUG}-phuc)-0[1-5]"
    slug = metadata["id"].split("/")[-1]
    if (not re.fullmatch(id_pattern, metadata["id"]) or metadata["code_file"] != f"{slug}.ipynb"
            or metadata["enable_internet"] or metadata["is_private"] is not True):
        raise ValueError("Expected an original private Source-ID Top 8 shard bundle")
    if source.resolve() == output.resolve():
        raise ValueError("The resume folder must differ from the original bundle folder")
    notebook = source / metadata["code_file"]
    output.mkdir(parents=True, exist_ok=True)
    destination = output / notebook.name
    if destination.exists() and file_hash(destination) != file_hash(notebook):
        raise ValueError("A different notebook already exists in the resume folder")
    if not destination.exists():
        temporary = destination.with_suffix(".tmp")
        shutil.copyfile(notebook, temporary)
        temporary.replace(destination)
    metadata["dataset_sources"] = list(dict.fromkeys([*metadata["dataset_sources"], *datasets]))
    write_json(output / "kernel-metadata.json", metadata)
    print(f"Staged {slug} with its original notebook and checkpoint datasets in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sourced-full", action="store_true", help="Build all ten Source-ID Top 8 notebooks (default).")
    mode.add_argument("--resume-bundle", type=Path, help="Original shard folder with the notebook and Kaggle metadata.")
    parser.add_argument("--resume-checkpoints-dataset", action="append", default=[], metavar="OWNER/SLUG")
    parser.add_argument("--output", type=Path, help="Destination for rebuilt shards or a staged resume bundle.")
    parser.add_argument("--cirr", type=Path, default=ROOT / "data/CIRR")
    parser.add_argument("--mining", type=Path, default=MINING)
    parser.add_argument("--cohort", type=Path, default=COHORT, help="Original locked pilot cohort JSON.")
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="Verified shared-graph v4 pilot ZIP.")
    args = parser.parse_args()
    datasets = args.resume_checkpoints_dataset
    if (bool(datasets) != bool(args.resume_bundle)
            or any(not re.fullmatch(r"[\w-]+/[\w-]+", dataset) for dataset in datasets)):
        parser.error("Resume requires --resume-bundle and at least one --resume-checkpoints-dataset OWNER/SLUG")
    if args.resume_bundle:
        output = args.output or HISTORY / "sources-top8-direct-resume" / args.resume_bundle.name
        stage_resume(args.resume_bundle, output, datasets)
    else:
        output = args.output or HISTORY / "sources-top8-direct-rebuild"
        if output.resolve() == (HISTORY / "sources-top8-direct").resolve():
            parser.error("Choose a different --output to preserve the notebooks used by the existing runs")
        build(args, output)


if __name__ == "__main__":
    main()
