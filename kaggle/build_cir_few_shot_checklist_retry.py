"""Build six private CIRR few-shot and checklist retry notebooks of 180 queries each."""
from __future__ import annotations

import argparse
import ast
from base64 import b64decode
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
import zlib

from build_cir_anchor_rejudge import ACCOUNTS, fresh_cases
from build_cir_candidate_judge import ARTIFACTS, COHORT, HISTORY, METADATA, MINING, ROOT, QWEN, load_cohort, write_bundle
from build_cir_s1_mining_notebooks import git
from cir_anchor_rejudge import MAX_RETRIES
from cir_candidate_runtime import FLAGS, load_pairs, train_assets
from cir_candidate_sources import source_options
from cir_few_shot_checklist_retry import PROTOCOL, anchor_records
from cir_labels_core import digest, file_hash, read_json, write_json


MINING_BUNDLE = ARTIFACTS / "cirr-hard-anchor-v1"
FEW_SHOT_NOTEBOOK = (
    HISTORY / "sources-top8-direct-few-shot/phuc-few-shot-01/cirr-judge-32b-top8-direct-phuc-few-shot-01.ipynb"
)
FEW_SHOT_NOTEBOOK_SHA256 = "f3365c4691ee4a07bb085a0af263747abbd14ee34239b82494e4ee13bc39093e"
CHECKLIST_NOTEBOOK = MINING_BUNDLE / "remote-audit/thang/cirr-anchor-rejudge-32b-thang-01.ipynb"
CHECKLIST_NOTEBOOK_SHA256 = "5de3fd1c0bdf50c86a1e0cae1823995eb99b223facdaab022699aad3c1423e89"
RETRY_FIELDS = (
    "image_edge", "retry_edge", "image_cache_size", "compile_tokens", "observe_tokens",
    "main_batch_size", "recheck_batch_size", "retry_oom",
)
BASELINE_FIELDS = (
    "qwen", "backend", "main_batch_size", "main_tokens", "direct_tokens", "image_edge", "anchor_cap",
    "retry_oom", "image_cache_size", "direct_few_shot",
)
SLUG = "cirr-few-shot-checklist-retry-32b-180"
QUERY_COUNT = 180
NOTEBOOKS_PER_ACCOUNT = 2
FRESH_POOL_SIZE = 1176
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from cir_few_shot_checklist_retry import run
run(CONFIG)
"""


def read_bundle(path: Path, sha256: str) -> dict:
    if file_hash(path) != sha256:
        raise ValueError(f"Notebook checksum mismatch: {path}")
    data = read_json(path)
    payload, = (
        ast.literal_eval(node.args[0])
        for cell in data["cells"] if cell["cell_type"] == "code"
        for node in ast.walk(ast.parse("".join(cell["source"])))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "b64decode"
    )
    return json.loads(zlib.decompress(b64decode(payload, validate=True)))


def locked_judge_bundle() -> tuple[dict, dict]:
    few_shot = read_bundle(FEW_SHOT_NOTEBOOK, FEW_SHOT_NOTEBOOK_SHA256)
    checklist = read_bundle(CHECKLIST_NOTEBOOK, CHECKLIST_NOTEBOOK_SHA256)
    baseline_config, retry_config = few_shot["config"], checklist["config"]
    modules = dict(few_shot["modules"])
    if any(checklist["modules"][name] != source for name, source in modules.items()):
        raise ValueError("The two historical judges have different shared modules")
    if (baseline_config["qwen"] != QWEN or retry_config["qwen"] != QWEN
            or baseline_config["direct_few_shot"] is not True
            or any(config[flag] is not value for config in (baseline_config, retry_config)
                   for flag, value in FLAGS.items())):
        raise ValueError("Unexpected historical judge model, method or eligibility flags")
    sources_path = ROOT / "kaggle/cir_candidate_sources.py"
    if sources_path.read_text(encoding="utf-8") != modules[sources_path.name]:
        raise ValueError("Local Source-ID builder differs from the historical notebook")
    modules["cir_checklist_retry_v1.py"] = checklist["modules"]["cir_anchor_rejudge.py"]
    modules["cir_few_shot_checklist_retry.py"] = (
        ROOT / "kaggle/cir_few_shot_checklist_retry.py"
    ).read_text(encoding="utf-8")
    config = {
        **{key: baseline_config[key] for key in BASELINE_FIELDS},
        "judge_protocol": PROTOCOL,
        "checklist_retry": {**{key: retry_config[key] for key in RETRY_FIELDS},
                            "max_anchor_retries": MAX_RETRIES},
        "recheck_batch_size": retry_config["recheck_batch_size"],
        "baseline_notebook_sha256": FEW_SHOT_NOTEBOOK_SHA256,
        "checklist_notebook_sha256": CHECKLIST_NOTEBOOK_SHA256,
    }
    return config, modules


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / f"{SLUG}-parallel")
    parser.add_argument("--owners", nargs=len(ACCOUNTS), default=[owner for _, owner in ACCOUNTS],
                        metavar=("THANG", "PHUC", "KIM"))
    parser.add_argument("--fresh-mining", type=Path, default=MINING_BUNDLE / "mining-output/cirr-s1-mining-review.zip")
    args = parser.parse_args()

    judge_config, modules = locked_judge_bundle()
    cirr = ROOT / "data/CIRR"
    original, metadata = load_cohort(cirr, MINING, read_json(COHORT))
    pool = fresh_cases(args.fresh_mining, read_json(MINING_BUNDLE / "mining-roster.json"), original,
                       cirr, metadata["cirr_train_id"], FRESH_POOL_SIZE)
    shard_count = NOTEBOOKS_PER_ACCOUNT * len(ACCOUNTS)
    rng = random.Random(metadata["seed"])
    first = rng.sample(pool, QUERY_COUNT)
    first_ids = {case["base_query_id"] for case in first}
    reserve = [case for case in pool if case["base_query_id"] not in first_ids]
    additional = rng.sample(reserve, QUERY_COUNT * (shard_count - 1))
    cohort = [*first, *additional]
    config = {
        **metadata, **judge_config,
        "mining_sha256": file_hash(args.fresh_mining), "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")), **FLAGS,
    }
    pairs, _ = load_pairs({**config, "cohort": cohort, "cohort_size": len(cohort)}, cirr)
    if len(pairs) != len({row["pair_id"] for row in pairs}) or len(pairs) != len(cohort) * 8:
        raise ValueError("Each new query must have eight unique pairs")
    anchors = anchor_records(cohort, pairs)
    images = read_json(cirr / METADATA[1])
    train_assets(cirr, {row["candidate_id"]: images[row["candidate_id"]] for row in anchors.values()})
    pairs_by_query = defaultdict(list)
    for pair in pairs:
        pairs_by_query[pair["query_id"]].append(pair)
    additional.sort(key=lambda case: (
        anchors[case["base_query_id"]]["selection"]["origin"], case["difficulty"]["category"],
    ))
    cohorts = [first, *(additional[index::shard_count - 1] for index in range(shard_count - 1))]
    if any(len(shard) != QUERY_COUNT for shard in cohorts):
        raise RuntimeError("Expected exactly 180 new queries per notebook")
    jobs = []
    for account_index, ((role, _), owner) in enumerate(zip(ACCOUNTS, args.owners, strict=True)):
        for index in range(NOTEBOOKS_PER_ACCOUNT):
            shard = f"{role}-{index + 1:02d}"
            cases = cohorts[account_index * NOTEBOOKS_PER_ACCOUNT + index]
            query_ids = [case["base_query_id"] for case in cases]
            shortlist = [pair for qid in query_ids for pair in pairs_by_query[qid]]
            probe_ids = [qid for qid in query_ids if anchors[qid]["selection"]["origin"] == "anchor_probe"]
            job_config = {
                **config, "shard": shard, "cohort": cases, "cohort_size": len(cases),
                "judge_sources": {case["base_query_id"]: source_options(case["base_query_id"], case["modification"])
                                  for case in cases},
            }
            folder = args.output / shard
            slug = f"{SLUG}-{shard}"
            title = f"CIRR Few Shot Checklist Retry 32B 180 {role.title()} {index + 1:02d}"
            write_bundle(folder, owner, slug, title, job_config, modules, entry=ENTRY)
            meta = read_json(folder / "kernel-metadata.json")
            notebook = folder / meta["code_file"]
            notebook_sha = file_hash(notebook)
            written = read_bundle(notebook, notebook_sha)
            if (written["modules"] != modules
                    or written["config"] != {**job_config, "implementation": digest([modules, ENTRY])}):
                raise RuntimeError("Packed notebook differs from the verified config and modules")
            jobs.append({
                "id": meta["id"], "path": shard, "code_file": meta["code_file"], "query_count": len(cases),
                "shortlist_pair_count": len(shortlist), "anchor_probe_count": len(probe_ids),
                "review_pair_count": len(shortlist) + len(probe_ids),
                "query_ids": query_ids, "anchor_probe_query_ids": probe_ids,
                "difficulty_counts": dict(Counter(case["difficulty"]["category"] for case in cases)),
                "shortlist_pair_ids_sha256": digest([pair["pair_id"] for pair in shortlist]),
                "notebook_sha256": notebook_sha,
            })
            print(f"{meta['id']}: {len(cases)} queries, {len(shortlist)} shortlist pairs, {len(probe_ids)} slot-9 targets.")
    staged_ids = [qid for job in jobs for qid in job["query_ids"]]
    if len(staged_ids) != len(set(staged_ids)) or set(staged_ids) != {case["base_query_id"] for case in cohort}:
        raise RuntimeError("Notebook query sets overlap or omit selected queries")
    probe_count = sum(job["anchor_probe_count"] for job in jobs)
    write_json(args.output / "plan.json", {
        "judge_protocol": PROTOCOL, "query_count": len(cohort), "queries_per_notebook": QUERY_COUNT,
        "shortlist_pair_count": len(pairs), "anchor_probe_count": probe_count,
        "review_pair_count": len(pairs) + probe_count, "jobs": jobs,
        "mining_sha256": config["mining_sha256"],
        "baseline_notebook_sha256": FEW_SHOT_NOTEBOOK_SHA256, "checklist_notebook_sha256": CHECKLIST_NOTEBOOK_SHA256,
        "retry_trigger": "negative_or_hard_negative_before_anchor_override", **FLAGS,
    })


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
