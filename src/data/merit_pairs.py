"""Read the team's train-only ZIP. Keep all evaluation data outside this loader."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import posixpath
import random
from typing import Any
from zipfile import ZipFile

from src.data.schemas import DatasetSplitGuard

CIRR_TRAIN_SHA = {
    "captions/cap.rc2.train.json": "ca21ead38fb9487e432cb01339e5bc1a0693a982daff52197eab8e517e8c8a36",
    "image_splits/split.rc2.train.json": "7b3f2211ff67e527190754ab778321a3c83f0baa6150d1e6c19646ec25c3bcb9",
}


@dataclass(slots=True, frozen=True)
class MeritQuery:
    query_id: str
    text: str
    references: tuple[str, ...]
    positives: tuple[str, ...]
    negatives: tuple[str, ...]

    @property
    def images(self) -> tuple[str, ...]:
        return self.references + self.positives + self.negatives


def split_queries(
    queries: list[MeritQuery], hashes: dict[str, str], fraction: float, seed: int,
) -> tuple[list[MeritQuery], list[MeritQuery]]:
    """Keep connected components of shared images (including aliases) together."""
    if not 0 < fraction < 1:
        raise ValueError("dev_fraction must be in (0, 1)")
    linked: dict[str, list[int]] = defaultdict(list)
    for i, query in enumerate(queries):
        for key in query.images:
            linked[hashes[key]].append(i)
    order = list(range(len(queries)))
    random.Random(seed).shuffle(order)
    dev: set[int] = set()
    seen: set[int] = set()
    target = max(1, round(len(queries) * fraction))
    for i in order:
        if i in seen:
            continue
        component = set()
        stack = [i]
        while stack:
            j = stack.pop()
            if j not in seen:
                seen.add(j)
                component.add(j)
                for key in queries[j].images:
                    stack.extend(linked.pop(hashes[key], []))
        if len(dev) + len(component) <= target:
            dev.update(component)
        if len(dev) == target:
            break
    if not dev or len(dev) == len(queries):
        raise ValueError("No nonempty image-disjoint train/dev split")
    return ([q for i, q in enumerate(queries) if i not in dev],
            [q for i, q in enumerate(queries) if i in dev])


def parse_merit(rows: list[dict[str, Any]]) -> tuple[list[MeritQuery], int]:
    queries = []
    skipped = 0
    seen = set()
    for row in rows:
        if row.get("source") != "MERIT":
            continue
        qid = row["query_id"]
        if (row.get("train_eligible") is not True or qid in seen
                or (row["source_manifest"], row["original_split"]) not in {
                    ("merit", "train"), ("merit_shoes", "train"), ("merit_multi", "test"),
                }):
            raise ValueError(f"Unexpected MERIT training row: {qid}")
        seen.add(qid)
        q = MeritQuery(qid, row["modification_text"], tuple(row["reference_ids"]),
                       tuple(row["target_hard"]), tuple(row["hard_negative_ids"]))
        if (len(q.references) != 2 or not q.positives or not q.text.strip()
                or not set(q.positives) <= set(row["positive_ids"])
                or set(q.negatives) & set(row["positive_ids"])
                or len(set(q.images)) != len(q.images)
                or any(not key.startswith("merit:") for key in q.images)):
            raise ValueError(f"Invalid or conflicting MERIT labels: {qid}")
        if q.negatives:
            queries.append(q)
        else:
            skipped += 1
    return queries, skipped


def cirr_query(item: dict[str, Any]) -> MeritQuery | None:
    ref, target = item["reference"], item["target_hard"]
    plausible = {k for k, v in item.get("target_soft", {}).items() if float(v) >= 0.5}
    negatives = sorted(set(item["img_set"]["members"]) - plausible - {ref, target})
    if not negatives or target == ref:
        return None
    return MeritQuery(f"cirr:train:{item['pairid']}", item["caption"], (ref,), (target,), tuple(negatives))


def mix_cirr(train: list[MeritQuery], candidates: list[MeritQuery], percent: int, seed: int) -> list[MeritQuery]:
    """Nested substitutions at fixed positions, leaving the epoch length unchanged."""
    count = round(len(train) * percent / 100)
    if not 0 <= percent <= 100 or count > len(candidates):
        raise ValueError("Invalid CIRR mixture")
    positions = list(range(len(train)))
    mixed = list(train)
    pool = list(candidates)
    # A separate stream avoids placing all substitutions first in epoch one.
    rng = random.Random(f"mixture:{seed}")
    rng.shuffle(positions)
    rng.shuffle(pool)
    for i, query in zip(positions[:count], pool[:count], strict=True):
        mixed[i] = query
    return mixed


def load_merit(
    path: Path, config: dict[str, Any],
) -> tuple[list[MeritQuery], list[MeritQuery], dict[str, bytes], int]:
    """Validate manifests and cache only the compressed MERIT images in RAM."""
    DatasetSplitGuard.assert_trainable("MERIT", path)
    root = "data/cirr_distill"
    with ZipFile(path) as archive:
        def manifest(name: str) -> bytes:
            raw = archive.read(f"{root}/{name}")
            if sha256(raw).hexdigest() != config["manifest_sha256"][name]:
                raise ValueError(f"Unexpected training manifest: {name}")
            return raw

        queries, skipped = parse_merit(json.loads(manifest("queries_train.json")))
        corpus = {r["image_id"]: r["image_path"] for r in json.loads(manifest("corpus_train.json"))}
        records = {r["image_id"]: r for r in map(json.loads, manifest("images.jsonl").splitlines())}
        ids = {key for q in queries for key in q.images}
        DatasetSplitGuard.assert_no_eval_overlap("MERIT", ids)
        for q in queries:
            for key in q.positives + q.negatives:
                if corpus[key] != records[key]["image_path"]:
                    raise ValueError(f"Gallery path mismatch for {key}")
        hashes = {key: records[key]["sha256"] for key in ids}
        train, dev = split_queries(queries, hashes, config["dev_fraction"], config["seed"])
        percent = config.get("training", {}).get("cirr_percent", 0)
        if percent:
            DatasetSplitGuard.assert_trainable("CIRR", path)
            data = {}
            for name, expected in CIRR_TRAIN_SHA.items():
                raw = archive.read(f"data/CIRR/{name}")
                if sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Unexpected CIRR train manifest: {name}")
                data[name] = json.loads(raw)
            gallery = data["image_splits/split.rc2.train.json"]
            DatasetSplitGuard.assert_no_eval_overlap("CIRR", gallery)
            dev_hashes = {hashes[k] for q in dev for k in q.images}
            candidates = [q for item in data["captions/cap.rc2.train.json"]
                          if (q := cirr_query(item)) is not None
                          and all(k in gallery and records[k]["sha256"] not in dev_hashes for k in q.images)]
            train = mix_cirr(train, candidates, percent, config["seed"])
            ids = {key for q in train + dev for key in q.images}
            DatasetSplitGuard.assert_no_eval_overlap("MERIT+CIRR", ids)
            hashes = {key: records[key]["sha256"] for key in ids}
        images = {}
        for key in sorted(ids):
            member = posixpath.normpath(posixpath.join(root, records[key]["image_path"]))
            if key.startswith("train-") and percent:
                expected_path = posixpath.normpath(posixpath.join("data/CIRR", gallery[key]))
                if member != expected_path or not member.startswith("data/CIRR/train/"):
                    raise ValueError(f"Unexpected CIRR train image: {member}")
            elif not member.startswith("data/external_cir/merit"):
                raise ValueError(f"Unexpected MERIT image path: {member}")
            raw = archive.read(member)
            if sha256(raw).hexdigest() != hashes[key]:
                raise ValueError(f"Corrupt image: {key}")
            images[key] = raw
    return train, dev, images, skipped
