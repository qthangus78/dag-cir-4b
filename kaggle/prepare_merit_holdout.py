"""Recover only the frozen MERIT test subset from pinned Parquet row groups."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import posixpath
import sys
from typing import Any
from zipfile import ZipFile

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.import_merit_cir import (HOLDOUT, RESOLVE, HttpRange, cached_asset, index, make_bundle,
                                      pixel_hash, pq, publish, read_rows, write_json)
from src.data.schemas import DatasetSplitGuard

DATA = ROOT / "data/merit_holdout"
CACHE = DATA / "parquet_cache"
WORK = ROOT / "outputs/merit_holdout"


def collect_shard(job: tuple[str, list[tuple[str, dict[str, Any]]]]) -> None:
    shard, rows = job
    with HttpRange(f"{RESOLVE}/{shard}", rows[0][1]["size"]) as source:
        file = pq.ParquetFile(source)
        for group in sorted({v["row_group"] for _, v in rows}):
            records = file.read_row_group(group, columns=["image", "idx", "class"], use_threads=False)
            for key, item in rows:
                if item["row_group"] != group:
                    continue
                i = item["row"]
                if records["idx"][i].as_py() != key:
                    raise ValueError(f"Unexpected product at {shard}/{group}/{i}")
                data = records["image"][i].as_py()["bytes"]
                digest, extension = pixel_hash(data)
                name = key + extension
                (CACHE / name).write_bytes(data)
                write_json(CACHE / (key + ".json"), dict(
                    image_id=key, filename=name, pixel_sha256=digest, category=records["class"][i].as_py(),
                    offset=item["offset"], source_shard=shard,
                ))
            del records


def train_pixels() -> None:
    path = ROOT / "data/CS419_CIR_train.zip"
    DatasetSplitGuard.assert_trainable("MERIT+CIRR", path)
    ids = set()
    for percent in (0, 10, 20):
        folder = ROOT / f"outputs/bce_mix/train/bce_mix_{percent}"
        ids.update(json.loads((folder / "split.json").read_text(encoding="utf-8"))["train"])
    with ZipFile(path) as archive:
        root = "data/cirr_distill"
        rows = json.loads(archive.read(root + "/queries_train.json"))
        if not ids <= {row["query_id"] for row in rows} | {row.get("base_query_id") for row in rows}:
            raise ValueError("Unresolved training queries")
        keys = {k for row in rows if row["query_id"] in ids or row.get("base_query_id") in ids
                for field in ("reference_ids", "positive_ids", "hard_negative_ids") for k in row[field]}
        DatasetSplitGuard.assert_no_eval_overlap("MERIT+CIRR", keys)
        paths = {r["image_id"]: posixpath.normpath(posixpath.join(root, r["image_path"]))
                 for r in map(json.loads, archive.read(root + "/images.jsonl").splitlines())}

        def fingerprint(key: str) -> tuple[str, str]:
            return key, pixel_hash(archive.read(paths[key]))[0]

        with ThreadPoolExecutor(4) as pool:
            write_json(WORK / "train_pixels.json", dict(pool.map(fingerprint, sorted(keys))))


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = DATA / "queries-test.json"
    if not path.exists():
        response = requests.get(RESOLVE + "/queries-test.json", timeout=75)
        response.raise_for_status()
        path.write_bytes(response.content)
    if sha256(path.read_bytes()).hexdigest() != "826fc143f318e0b15847361c0a2a612680d89ba546cd5da0bd373db3a6c529b8":
        raise ValueError("Unexpected MERIT release")
    groups = read_rows(path, "test")
    bundle = make_bundle([q for c, count in HOLDOUT.items() for q in groups[c][:count]])
    plan = {"test": bundle, "train": {"needed_ids": []}}
    positions = index(DATA, plan, 16, splits=("test",))["test"]["positions"]
    if positions.keys() != set(bundle["needed_ids"]):
        raise ValueError("Incomplete product index")
    jobs = defaultdict(list)
    for key, item in positions.items():
        if cached_asset(CACHE, key) is None:
            jobs[item["shard"]].append((key, item))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(collect_shard, jobs.items()))
    assets = {k: cached_asset(CACHE, k) for k in positions}
    publish(DATA, "test", bundle, CACHE, assets, set(), {})
    DatasetSplitGuard.register_eval_only(DATA, list(assets) + ["merit:" + k for k in assets])
    train_pixels()


if __name__ == "__main__":
    main()
