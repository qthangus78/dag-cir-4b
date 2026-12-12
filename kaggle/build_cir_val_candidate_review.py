"""Build six private 32B checklist notebooks for the verified 450-query CIRR val shortlist."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from build_cir_anchor_rejudge import ACCOUNTS
from build_cir_candidate_judge import ARTIFACTS, ROOT, write_bundle
from build_cir_few_shot_checklist_retry import locked_judge_bundle, read_bundle
from build_cir_s1_mining_notebooks import git
from cir_candidate_runtime import FLAGS
from cir_candidate_sources import source_options
from cir_few_shot_checklist_retry import anchor_records
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_val_candidate_review import METADATA, PURPOSE, load_val_inputs


SOURCE = ARTIFACTS / "cirr-val-s1-rerank8b-450"
OUTPUT = ARTIFACTS / "cirr-val-checklist-retry-32b-450"
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from cir_few_shot_checklist_retry import run
from cir_val_candidate_review import load_val_inputs
run(CONFIG, load_inputs=load_val_inputs)
"""


def frozen_cohort(source: Path) -> tuple[list[dict], dict]:
    verified = read_json(source / "verified-results.json")
    roster = read_json(source / "roster.json")
    archive_path = source / verified["archive"]
    reviews_path = source / "review-candidates.jsonl"
    if verified["status"] != "complete" or file_hash(archive_path) != verified["archive_sha256"]:
        raise ValueError("Expected the verified val mining archive")
    with ZipFile(archive_path) as archive:
        queries = [json.loads(line) for line in archive.read("queries.jsonl").splitlines()]
        shortlist = [json.loads(line) for line in archive.read("candidates.jsonl").splitlines()]
    if [row["original_query_id"] for row in queries] != roster["query_ids"] or len(queries) != 450:
        raise ValueError("Unexpected val mining roster")
    img_sets = {row["query_id"]: row["img_set_id"] for row in roster["cohort"]}
    original = {(row["base_query_id"], row["image_id"]): row for row in shortlist}
    if len(original) != len(shortlist) or len(original) != verified["shortlist_count"]:
        raise ValueError("Mining shortlist has duplicate pairs")
    used, candidates = set(), defaultdict(list)
    review_rows = [json.loads(line) for line in reviews_path.read_text(encoding="utf-8").splitlines()]
    for row in review_rows:
        qid, image_id = row["base_query_id"], row["image_id"]
        aliases = {(qid, alias) for alias in row["equivalent_candidate_ids"]}
        raw = original[qid, image_id]
        if ((qid, image_id) not in aliases or aliases & used or not aliases <= original.keys()
                or any(row[key] != value for key, value in raw.items())):
            raise ValueError(f"Invalid pixel-deduplicated review row for {qid} and {image_id}")
        used.update(aliases)
        if row["is_official_anchor"] or (not row["same_pixels_as_reference"] and not row["same_pixels_as_official_target"]):
            candidates[qid].append({key: row[key] for key in (
                "image_id", "selection_slot", "selection_branch", "s1_rank", "s1_score", "rerank_rank",
                "rerank_score", "equivalent_candidate_ids", "existing_target_soft",
            )})
    if used != original.keys() or len(review_rows) != verified["review_count"]:
        raise ValueError("Pixel-deduplicated rows must cover the original shortlist")
    cases = []
    for query in queries:
        qid = query["base_query_id"]
        reference, = query["reference_ids"]
        cases.append({
            "base_query_id": qid, "img_set_id": img_sets[query["original_query_id"]], "reference_id": reference,
            "anchor_id": query["anchor_positive"], "modification": query["modification_text"],
            "candidates": sorted(candidates[qid], key=lambda row: row["selection_slot"]),
            "cohort_reason": PURPOSE,
        })
    return cases, {
        "mining_sha256": verified["archive_sha256"], "review_candidates_sha256": file_hash(reviews_path),
        "mining_cohort_sha256": roster["cohort_sha256"],
        "cirr_val_id": roster["cirr_val_id"],
        "expected_additional_pair_count": verified["additional_candidate_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    judge_config, modules = locked_judge_bundle()
    modules["cir_val_candidate_review.py"] = (ROOT / "kaggle/cir_val_candidate_review.py").read_text(encoding="utf-8")
    cases, provenance = frozen_cohort(args.source)
    cirr = ROOT / "data/CIRR"
    config = {
        **judge_config, **provenance, **FLAGS, "split": "val", "purpose": PURPOSE,
        "source_hashes": {name: file_hash(cirr / name) for name in METADATA},
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
    }
    if digest(list(config["source_hashes"].values())) != config["cirr_val_id"]:
        raise ValueError("Local val metadata differs from the frozen mining roster")
    pairs, _ = load_val_inputs({**config, "cohort": cases, "cohort_size": len(cases)}, cirr)
    if sum(not row["is_official_anchor"] for row in pairs) != provenance["expected_additional_pair_count"]:
        raise ValueError("Review rows differ from the verified additional-candidate count")
    anchors = anchor_records(cases, pairs)
    additional_by_query = Counter(row["query_id"] for row in pairs if not row["is_official_anchor"])
    cases.sort(key=lambda case: (
        -(len(case["candidates"]) + (anchors[case["base_query_id"]]["selection"]["origin"] == "anchor_probe")),
        anchors[case["base_query_id"]]["selection"]["origin"], case["base_query_id"],
    ))
    jobs = []
    for position, (role, owner) in enumerate(ACCOUNTS):
        for index in range(2):
            shard = f"{role}-{index + 1:02d}"
            cohort = cases[position * 2 + index::6]
            ids = [case["base_query_id"] for case in cohort]
            shard_config = {
                **config, "shard": shard, "cohort": cohort, "cohort_size": len(cohort),
                "judge_sources": {case["base_query_id"]: source_options(case["base_query_id"], case["modification"])
                                  for case in cohort},
            }
            title = f"CIRR Val Checklist Retry 32B {role.title()} {index + 1:02d}"
            slug = f"cirr-val-checklist-retry-32b-{shard}"
            folder = args.output / shard
            write_bundle(folder, owner, slug, title, shard_config, modules, entry=ENTRY)
            notebook = folder / f"{slug}.ipynb"
            sha = file_hash(notebook)
            bundle = read_bundle(notebook, sha)
            if bundle != {"config": {**shard_config, "implementation": digest([modules, ENTRY])}, "modules": modules}:
                raise ValueError(f"Serialized content differs for {shard}")
            additional = sum(additional_by_query[qid] for qid in ids)
            jobs.append({
                "id": f"{owner}/{slug}", "owner": owner, "path": shard, "query_ids": ids, "query_count": len(ids),
                "additional_pair_count": additional, "review_pair_count": additional + len(ids),
                "anchor_probe_count": sum(anchors[qid]["selection"]["origin"] == "anchor_probe" for qid in ids),
                "notebook_sha256": sha,
            })
    if any(job["query_count"] != 75 for job in jobs) or len({qid for job in jobs for qid in job["query_ids"]}) != 450:
        raise ValueError("The six shards must partition the frozen 450-query roster")
    write_json(args.output / "plan.json", {"config": config, "jobs": jobs})
    for job in jobs:
        print(f'{job["id"]} {job["query_count"]} queries, {job["review_pair_count"]} pairs', flush=True)


if __name__ == "__main__":
    main()
