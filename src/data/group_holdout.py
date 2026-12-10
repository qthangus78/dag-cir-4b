"""Frozen, image-connected CIRR audit selections; no model predictions are used."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


def file_sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def method_for(config: dict, profile: str, prompt: str) -> dict:
    return {"teacher": config["profiles"][profile], "prompt_version": config["prompt_version"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "max_new_tokens": config["max_new_tokens"], "min_pixels": config["min_pixels"],
            "max_pixels": config["max_pixels"], "schema_retries": config.get("schema_retries", 0)}


def contexts(dataset: Any) -> dict[str, set[str]]:
    return {q.query_id: set(q.reference_ids + q.group_members) |
            dataset.qrels[q.query_id].positive_ids for q in dataset.queries if q.query_id in dataset.qrels}


def components(dataset: Any, hashes: dict[str, str], soft: dict[str, list[str]]) -> dict[str, str]:
    parent = {c.image_id: c.image_id for c in dataset.corpus}
    def find(x: str) -> str:
        if x not in parent:
            raise ValueError(f"Image outside guarded train corpus: {x}")
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(items: set[str]) -> None:
        roots = {find(i) for i in items}
        if roots:
            first = min(roots)
            for item in roots:
                parent[item] = first
    for qid, ids in contexts(dataset).items():
        union(ids | set(soft.get(qid, [])))
    duplicate_groups: dict[str, set[str]] = {}
    if set(hashes) != set(parent):
        raise ValueError("Image hash inventory must cover the entire train corpus")
    for iid, sha in hashes.items():
        duplicate_groups.setdefault(sha, set()).add(iid)
    for ids in duplicate_groups.values():
        union(ids)
    return {iid: find(iid) for iid in sorted(parent)}


def make_manifest(dataset: Any, exposed: set[str], hashes: dict[str, str], soft: dict[str, list[str]],
                  count: int, seed: int, method: dict[str, Any], calibration: list[dict[str, str]]) -> dict[str, Any]:
    graph = components(dataset, hashes, soft)
    excluded = {graph[i] for i in exposed if i in graph}
    groups: dict[str, list[Any]] = {}
    for q in dataset.queries:
        rel = dataset.qrels.get(q.query_id)
        group = graph[q.reference_ids[0]]
        if group not in excluded and rel and rel.positive_ids and rel.hard_negative_ids:
            groups.setdefault(group, []).append(q)
    rank = lambda text: hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()
    selected = sorted(groups, key=rank)[:count]
    if count < 1 or len(selected) != count:
        raise ValueError(f"Need {count} independent groups; only {len(groups)} available")
    pairs = []
    for group in selected:
        q = min(groups[group], key=lambda q: rank(q.query_id))
        rel = dataset.qrels[q.query_id]
        rng = random.Random(f"{seed}:{q.query_id}")
        choices = [(rng.choice(sorted(rel.positive_ids)), "positive"),
                   (rng.choice(sorted(rel.hard_negative_ids)), "negative")]
        rng.shuffle(choices)
        pairs.extend({"query_id": q.query_id, "candidate_id": iid, "known_label": label,
                      "component": group} for iid, label in choices)
    selected_set = set(selected)
    return {"format_version": 1, "role": "independent_group_protocol_audit", "dataset": "CIRR", "split": "train",
            "seed": seed, "groups": count, "method": method, "pairs": pairs, "calibration_pairs": calibration,
            "image_sha256": hashes, "soft_target_ids": soft, "component_by_image": graph,
            "development_image_ids": sorted(exposed & graph.keys()),
            "excluded_components": sorted(excluded),
            "reserved_image_ids": sorted(i for i,g in graph.items() if g in selected_set),
            "reserved_query_ids": sorted(q.query_id for q in dataset.queries if graph[q.reference_ids[0]] in selected_set),
            "independence_scope": "image IDs, connected reference/group/targets, and byte-identical images; not semantic near-duplicate detection"}


def materialize(dataset: Any, specs: list[dict[str, str]]) -> list[dict[str, Any]]:
    queries = {q.query_id: q for q in dataset.queries}
    paths = {c.image_id: c.image_path for c in dataset.corpus}
    result = []
    seen = set()
    for item in specs:
        qid, iid, label = item["query_id"], item["candidate_id"], item["known_label"]
        if (qid, iid) in seen:
            raise ValueError("Duplicate audit pair")
        seen.add((qid,iid))
        q, rel = queries[qid], dataset.qrels[qid]
        valid = rel.positive_ids if label == "positive" else rel.hard_negative_ids if label == "negative" else set()
        if iid not in valid:
            raise ValueError("Manifest label/candidate does not match CIRR protocol")
        result.append({"query_id": qid, "candidate_id": iid, "known_label": label,
                       "known_label_source": "cirr_target_hard" if label == "positive" else "cirr_group_distractor_protocol",
                       "reference_ids": q.reference_ids, "reference_paths": q.reference_paths,
                       "candidate_path": paths[iid], "instruction": q.modification_text})
    return result


def load_selection(dataset: Any, path: Path, method: dict[str, Any], expected_sha: str) -> tuple[list[dict], list[dict], dict]:
    if file_sha(path) != expected_sha:
        raise ValueError("Audit manifest checksum mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("role") != "independent_group_protocol_audit":
        raise ValueError("Unknown audit format/role")
    if manifest["dataset"] != "CIRR" or manifest["split"] != "train" or manifest["method"] != method:
        raise ValueError("Frozen audit method/dataset mismatch")
    for relative, expected in manifest["metadata_sha256"].items():
        target = (dataset.root_dir / relative).resolve()
        target.relative_to(dataset.root_dir.resolve())
        if file_sha(target) != expected:
            raise ValueError("CIRR metadata differs from frozen audit")
    graph = components(dataset, manifest["image_sha256"], manifest["soft_target_ids"])
    if graph != manifest["component_by_image"]:
        raise ValueError("Audit graph mismatch")
    excluded = {graph[i] for i in manifest["development_image_ids"]}
    selected = {s["component"] for s in manifest["pairs"]}
    if excluded != set(manifest["excluded_components"]) or selected & excluded:
        raise ValueError("Development/audit component overlap")
    grouped: dict[str, list[dict]] = {}
    for s in manifest["pairs"]:
        grouped.setdefault(s["component"], []).append(s)
    queries = {q.query_id: q for q in dataset.queries}
    if len(grouped) != manifest["groups"] or any(len(v)!=2 or {s["known_label"] for s in v}!={"positive","negative"}
                                               or len({s["query_id"] for s in v})!=1 for v in grouped.values()):
        raise ValueError("Expected exactly one balanced query per independent group")
    for specs, is_audit in [(manifest["pairs"], True), (manifest["calibration_pairs"], False)]:
        for s in specs:
            group = graph[queries[s["query_id"]].reference_ids[0]]
            if graph[s["candidate_id"]] != group or (is_audit and group != s["component"]) or (not is_audit and group not in excluded):
                raise ValueError("Pair/calibration outside expected component")
    required_groups = selected | excluded
    paths = {c.image_id: Path(c.image_path) for c in dataset.corpus}
    required = {iid for iid,g in graph.items() if g in required_groups}
    for index, iid in enumerate(sorted(required), 1):
        if file_sha(paths[iid]) != manifest["image_sha256"][iid]:
            raise ValueError(f"Audit/development image changed: {iid}")
        if index % 500 == 0:
            print(f"[audit] verified {index}/{len(required)} context images", flush=True)
    actual_reserved = sorted(i for i,g in graph.items() if g in selected)
    if actual_reserved != manifest["reserved_image_ids"]:
        raise ValueError("Reserved image set mismatch")
    actual_queries = sorted(q.query_id for q in dataset.queries if graph[q.reference_ids[0]] in selected)
    if actual_queries != manifest["reserved_query_ids"]:
        raise ValueError("Reserved query set mismatch")
    return materialize(dataset, manifest["pairs"]), materialize(dataset, manifest["calibration_pairs"]), manifest
