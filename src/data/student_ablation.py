"""Guarded training-only candidates for a paired CIRR student experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.data.group_holdout import components, file_sha
from src.data.schemas import DatasetSplitGuard


def json_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def training_partition(train: Any, val: Any, audit_path: Path, expected_sha: str) -> dict:
    """Reserve whole audit components, and components sharing exact bytes with val."""
    DatasetSplitGuard.assert_trainable("CIRR train student ablation", train.root_dir)
    DatasetSplitGuard.assert_no_eval_overlap("CIRR/train student", (x.image_id for x in train.corpus))
    DatasetSplitGuard.assert_no_eval_overlap("CIRR/val selection", (x.image_id for x in val.corpus))
    if file_sha(audit_path) != expected_sha:
        raise ValueError("Reserved audit manifest checksum mismatch")
    manifest = json.loads(audit_path.read_text(encoding="utf-8"))
    if manifest["dataset"] != "CIRR" or manifest["split"] != "train":
        raise ValueError("Only CIRR train reservations are supported")
    for relative, expected in manifest["metadata_sha256"].items():
        target = (train.root_dir / relative).resolve()
        target.relative_to(train.root_dir.resolve())
        if file_sha(target) != expected:
            raise ValueError("CIRR train metadata differs from reservation")
    hashes = {}
    for index, item in enumerate(train.corpus, 1):
        path = Path(item.image_path).resolve()
        path.relative_to(train.root_dir.resolve())
        hashes[item.image_id] = file_sha(path)
        if index % 2000 == 0:
            print(f"[partition] hashed {index}/{len(train.corpus)} train images", flush=True)
    if hashes != manifest["image_sha256"]:
        raise ValueError("Train image inventory differs from frozen reservation")
    graph = components(train, hashes, manifest["soft_target_ids"])
    if graph != manifest["component_by_image"]:
        raise ValueError("Reservation component graph mismatch")
    val_hashes: dict[str,str] = {}
    for item in val.corpus:
        path = Path(item.image_path).resolve()
        path.relative_to(val.root_dir.resolve())
        val_hashes[item.image_id]=file_sha(path)
    val_metadata={name:file_sha(val.root_dir/name) for name in
                  ["captions/cap.rc2.val.json","image_splits/split.rc2.val.json"]}
    reserved = set(manifest["reserved_image_ids"])
    excluded = {graph[i] for i in reserved}
    val_bytes=set(val_hashes.values())
    val_overlap_groups = {graph[i] for i, sha in hashes.items() if sha in val_bytes}
    excluded |= val_overlap_groups
    allowed = {i for i, group in graph.items() if group not in excluded}
    query_ids = [q.query_id for q in train.queries if q.query_id in train.qrels
                 and train.qrels[q.query_id].positive_ids and set(q.reference_ids) <= allowed
                 and train.qrels[q.query_id].positive_ids <= allowed
                 and graph[q.reference_ids[0]] not in excluded]
    if not query_ids or not allowed or reserved & allowed:
        raise ValueError("Empty or contaminated training partition")
    return {"image_ids": sorted(allowed), "query_ids": query_ids, "image_sha256": hashes,
            "audit_manifest_sha256": expected_sha, "reserved_images": len(reserved),
            "reserved_queries": len(manifest["reserved_query_ids"]),
            "val_overlap_components_excluded": sorted(val_overlap_groups),
            "val_image_sha256": val_hashes, "val_metadata_sha256": val_metadata,
            "soft_target_ids": manifest["soft_target_ids"]}


def candidate_pairs(train: Any, partition: dict, specs: list[dict]) -> list[dict]:
    """Resolve paths from guarded train only; reject known/ambiguous/group candidates."""
    queries = {q.query_id: q for q in train.queries}
    paths = {c.image_id: c.image_path for c in train.corpus}
    allowed, query_ids = set(partition["image_ids"]), set(partition["query_ids"])
    seen = set()
    result = []
    for spec in specs:
        qid, iid = spec["query_id"], spec["candidate_id"]
        if qid not in query_ids or iid not in allowed or (qid, iid) in seen:
            raise ValueError("Candidate outside training partition or duplicated")
        seen.add((qid, iid))
        q = queries[qid]
        excluded = set(q.reference_ids + q.group_members) | train.qrels[qid].positive_ids
        excluded |= set(partition["soft_target_ids"].get(qid, []))
        excluded_hashes = {partition["image_sha256"][x] for x in excluded}
        if iid in excluded or partition["image_sha256"][iid] in excluded_hashes:
            raise ValueError("Candidate is already annotated, ambiguous, or an alias")
        result.append({"query_id": qid, "candidate_id": iid, "known_label": "unjudged",
                       "known_label_source": "unjudged_mined_train", "reference_ids": q.reference_ids,
                       "reference_paths": q.reference_paths, "candidate_path": paths[iid],
                       "instruction": q.modification_text})
    if not result:
        raise ValueError("No new teacher training candidates")
    return result


def load_candidates(train: Any, val: Any, path: Path, expected_sha: str,
                    audit_path: Path, audit_sha: str, teacher_method: dict) -> tuple[list[dict], dict]:
    if file_sha(path) != expected_sha:
        raise ValueError("Training candidate manifest checksum mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("role") != "cirr_student_training_candidates" or data.get("split") != "train":
        raise ValueError("Not a CIRR training candidate manifest")
    if data["audit_manifest_sha256"] != audit_sha or data["teacher_method"] != teacher_method:
        raise ValueError("Candidate teacher method/reservation mismatch")
    partition = training_partition(train, val, audit_path, audit_sha)
    if data["partition_sha256"] != json_sha(partition):
        raise ValueError("Candidate partition mismatch")
    return candidate_pairs(train, partition, data["pairs"]), data
