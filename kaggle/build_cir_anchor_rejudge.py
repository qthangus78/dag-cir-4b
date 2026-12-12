"""Build private CIRR anchor-rejudge notebooks from verified offline artifacts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from runpy import run_path
import sys
from zipfile import ZipFile

from build_cir_candidate_judge import (
    COHORT, HISTORY, METADATA, MINING, MODULES, QWEN, ROOT, SHARED, load_cohort, write_bundle,
)
from build_cir_s1_mining_notebooks import git
from cir_anchor_rejudge import JUDGE_PROTOCOL, MAX_RETRIES
from cir_candidate_runtime import FLAGS, load_pairs, train_assets
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_s1_mining import DEPTH, RERANKER_REVISION, S1_REVISION, score_pool

ACCOUNTS = (("thang", "thngtrnnhquc"), ("phuc", "ducphuc16"), ("kim", "thienkimtranvan"))
HISTORICAL = HISTORY / "sources-top8-direct/verified-output/audit-wave2-coverage.py"
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from cir_anchor_rejudge import run
run(CONFIG)
"""


def previous_failures(cohort: list[dict]) -> list[dict]:
    audit = run_path(str(HISTORICAL))
    verdicts = {}
    for name in (*audit["OLD_RUNS"], *audit["OTHER_RUNS"], *audit["AUDIT_RUNS"]):
        loader = audit["resolve_old"] if name in audit["OLD_RUNS"] else audit["load_completed"]
        _, _, rows, _ = loader(name)
        if not verdicts.keys().isdisjoint(rows):
            raise ValueError("Duplicate prior verdict")
        verdicts.update({pid: row["visual_label"] for pid, row in rows.items()})
    failed = []
    for case in cohort:
        pid = digest([case["base_query_id"], case["anchor_id"]])[:24]
        if verdicts.get(pid) in audit["NEGATIVES"]:
            failed.append({**case, "cohort_reason": "previous_32b_anchor_negative"})
    return failed


def difficulty(ranked: list[dict], anchor_id: str) -> tuple[tuple, dict]:
    anchor = next((row for row in ranked if row["image_id"] == anchor_id), None)
    s1_rank = anchor["s1_rank"] if anchor else DEPTH + 1
    rerank_rank = anchor["rerank_rank"] if anchor else DEPTH + 1
    competitor = next(row for row in ranked if row["image_id"] != anchor_id)
    margin = competitor["rerank_score"] - anchor["rerank_score"] if anchor else None
    if anchor is None:
        group = 0
        label = "s1_miss_top20"
    elif min(s1_rank, rerank_rank) > 8:
        group = 1
        label = "both_miss_top8"
    elif max(s1_rank, rerank_rank) > 8:
        group = 2
        label = "disagree_at_top8"
    elif min(s1_rank, rerank_rank) > 1:
        group = 3
        label = "both_miss_top1"
    elif max(s1_rank, rerank_rank) > 1:
        group = 4
        label = "disagree_at_top1"
    else:
        group = 5
        label = "both_top1"
    key = (group, -min(s1_rank, rerank_rank), -max(s1_rank, rerank_rank), -(margin or 0))
    return key, {
        "category": label, "s1_target_rank": s1_rank if anchor else None,
        "reranker_target_rank_within_s1": rerank_rank if anchor else None,
        "reranker_best_other_minus_target": margin, "best_other_id": competitor["image_id"],
    }


def fresh_cases(path: Path, roster: dict, banned: list[dict], cirr: Path,
                data_id: str, count: int) -> list[dict]:
    original = {case["base_query_id"] for case in banned}
    excluded_groups = {case["img_set_id"] for case in banned}
    annotations = {f'cirr:train:{row["pairid"]}': row for row in read_json(cirr / METADATA[0])}
    paths = read_json(cirr / METADATA[1])
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        data = list(map(json.loads, archive.read("reranked_top20.jsonl").splitlines()))
    s1 = manifest["s1"]
    if (s1["cirr_train_id"], s1["cohort_sha256"], s1["s1_revision"], manifest["reranker_revision"]) != (
            data_id, roster["cohort_sha256"], S1_REVISION, RERANKER_REVISION):
        raise ValueError("Fresh mining provenance differs from the pinned run")
    if s1["frozen_gallery"] != roster["frozen_gallery"] or any(manifest[key] is not value
                                                               for key, value in FLAGS.items()):
        raise ValueError("Frozen gallery or offline eligibility flags differ")
    query_ids = [row["base_query_id"] for row in data]
    if (query_ids != [f"cirr:train:{qid}" for qid in roster["query_ids"]]
            or not original.isdisjoint(query_ids) or len(set(query_ids)) != len(query_ids)):
        raise ValueError("Fresh mining roster overlaps or differs from the pinned run")
    groups = set()
    selected = []
    for row in data:
        qid = row["base_query_id"]
        annotation = annotations[qid]
        group, ref, anchor = annotation["img_set"]["id"], annotation["reference"], annotation["target_hard"]
        if (group in groups or group in excluded_groups or (row["source"], row["split"], row["reference_ids"],
                row["anchor_positive"], row["modification_text"]) != (
                    "cirr", "train", [ref], anchor, annotation["caption"])):
            raise ValueError(f"Unexpected query metadata for fresh query {qid}")
        groups.add(group)
        pool = sorted(row["candidates"], key=lambda item: item["s1_rank"])
        if any(item["image_id"] == ref or paths.get(item["image_id"]) != item["image_path"] for item in pool):
            raise ValueError(f"Invalid fresh mining candidate for {qid}")
        ordered, shortlist = score_pool(pool, [item["rerank_score"] for item in pool])
        if ordered != row["candidates"]:
            raise ValueError(f"Stored 8B ranks disagree with scores for {qid}")
        key, signals = difficulty(ordered, anchor)
        selected.append((key, qid, {
            "base_query_id": qid, "img_set_id": group, "reference_id": ref, "anchor_id": anchor,
            "modification": annotation["caption"], "cohort_reason": "fresh_s1_rerank8b_hard", "difficulty": signals,
            "candidates": [{**item, "base_query_id": qid, "source": "cirr", "split": "train",
                            "is_official_anchor": item["image_id"] == anchor} for item in shortlist],
        }))
    hard = [case for key, _, case in sorted(selected) if key[0] < 5]
    if len(hard) < count:
        raise ValueError(f"Only {len(hard)} difficult new queries among {len(data)} mined, need {count}")
    return hard[:count]


def split_groups(cases: list[dict], size: int) -> list[list[dict]]:
    groups = defaultdict(list)
    for case in cases:
        groups[case["img_set_id"]].append(case)
    if max(map(len, groups.values()), default=0) > size:
        raise ValueError("An image group cannot fit in separate shards")
    ordered = [case for group in groups.values() for case in group]
    return [batch for i in range(size) if (batch := ordered[i::size])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fresh-mining", type=Path)
    parser.add_argument("--total", type=int, default=1620)
    args = parser.parse_args()
    cirr = ROOT / "data/CIRR"
    cohort, metadata = load_cohort(cirr, MINING, read_json(COHORT))
    failed = previous_failures(cohort)
    if not failed or len(failed) >= args.total:
        raise ValueError("Unexpected number of historical anchor failures")
    fresh = []
    if args.fresh_mining:
        fresh = fresh_cases(args.fresh_mining, read_json(args.output / "mining-roster.json"), cohort,
                            cirr, metadata["cirr_train_id"], args.total - len(failed))
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8")
               for name in (*MODULES, "cir_anchor_rejudge.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    prev_shards = split_groups(failed, len(ACCOUNTS))
    fresh_shards = split_groups(fresh, 2 * len(ACCOUNTS)) if fresh else []
    git_commit = git("rev-parse", "HEAD")
    git_dirty = bool(git("status", "--porcelain"))
    shards = []
    for account_idx, (role, owner) in enumerate(ACCOUNTS):
        sequences = [prev_shards[account_idx], *fresh_shards[account_idx::len(ACCOUNTS)]]
        for index, cases in enumerate(sequences, 1):
            name = f"{role}-{index:02d}"
            slug = f"cirr-anchor-rejudge-32b-{name}"
            config = {
                **metadata, "cohort": cases, "cohort_size": len(cases), "qwen": QWEN,
                "judge_protocol": JUDGE_PROTOCOL, "max_anchor_retries": MAX_RETRIES,
                "image_edge": 672, "retry_edge": 896,
                "image_cache_size": 128, "compile_tokens": 500, "observe_tokens": 500,
                "main_batch_size": 8, "recheck_batch_size": 2, "retry_oom": True,
                "git_commit": git_commit, "git_dirty": git_dirty,
            }
            pairs, _ = load_pairs(config, cirr)
            paths = read_json(cirr / METADATA[1])
            train_assets(cirr, {case["anchor_id"]: paths[case["anchor_id"]] for case in cases})
            if len(pairs) != 8 * len(cases):
                raise ValueError("Expected eight valid shortlist pairs per query")
            folder = args.output / "judges" / name
            title = f"CIRR Anchor Rejudge 32B {role.title()} {index:02d}"
            write_bundle(folder, owner, slug, title, config, modules, entry=ENTRY)
            jobspec = read_json(folder / "kernel-metadata.json")
            shards.append({"id": jobspec["id"], "path": folder.relative_to(args.output).as_posix(),
                           "query_count": len(cases), "pair_count": len(pairs),
                           "query_ids": [case["base_query_id"] for case in cases],
                           "cohort_reason": cases[0]["cohort_reason"], "judge_protocol": JUDGE_PROTOCOL,
                           "notebook_sha256": file_hash(folder / jobspec["code_file"])})
            print(name, len(cases), len(pairs), "pairs verified")
    ids = [qid for shard in shards for qid in shard["query_ids"]]
    if len(ids) != len(set(ids)) or len(ids) != len(failed) + len(fresh):
        raise ValueError("Shards overlap or omit queries")
    write_json(args.output / "judge-plan.json", {
        "shards": shards, "rejudge_query_count": len(failed), "fresh_query_count": len(fresh),
        "fresh_query_target": args.total - len(failed),
        "fresh_categories": dict(Counter(row["difficulty"]["category"] for row in fresh)),
        "fresh_mining_sha256": file_hash(args.fresh_mining) if args.fresh_mining else None, **FLAGS,
    })
    print(f"Staged {len(failed)} historical anchor conflicts and {len(fresh)} fresh S1/8B queries.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
