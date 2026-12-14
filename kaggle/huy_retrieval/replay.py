"""Rebuild CIRR val stage-1 shortlists from the Huy notebook outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

INDEX_SHA256 = "d67c998d469b73c846ef7fe8a313459d2caefdfa10dd43a4457db940763c31af"


def load_orders(path: Path, key: str, ids: list[str], keys: set[str]) -> dict[str, list[int]]:
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != ids:
            raise ValueError(f"{path}: gallery order mismatch")
        query_ids = data["query_ids"].tolist()
        rows = data[key]
        if len(query_ids) != len(keys) or set(query_ids) != keys:
            raise ValueError(f"{path}: duplicate or missing query IDs")
        if rows.shape != (len(keys), 100) or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError(f"{path}: expected integer top 100")
        if rows.min() < 0 or rows.max() >= len(ids) or (np.diff(np.sort(rows)) == 0).any():
            raise ValueError(f"{path}: invalid or duplicate candidate")
        return dict(zip(query_ids, rows.tolist()))


def vote(order: list[int]) -> dict[int, float]:
    return {item: 1 / (10 + rank) for rank, item in enumerate(order, 1)}


def fuse(ref: int, skills: list[int], query: list[int], bge: list[int],
         cosine: list[float], hard: list[int], similarity: np.ndarray) -> list[int]:
    """Use the measured candidate pool. The reference and target labels never vote."""
    if any(ref in order for order in (skills, query, bge, hard)):
        raise ValueError("Reference leaked into rankings")
    if len(set(bge)) != len(bge) or len(bge) != len(cosine):
        raise ValueError("Misaligned BGE candidates")
    pool = list(dict.fromkeys(skills + bge))
    cos = np.asarray(cosine, dtype=np.float64)
    if not np.isfinite(cos).all() or np.ptp(cos) == 0:
        raise ValueError("Invalid BGE score range")
    scaled = dict(zip(bge, (cos - cos.min()) / np.ptp(cos) / 11))
    sv, hv, qv = vote(skills), vote(hard), vote(query)
    fixed = np.array([sv.get(k, 0) + .75 * hv.get(k, 0) + .25 * scaled.get(k, 0) for k in pool])
    penalty = np.exp(-.25 * similarity[ref, pool] - similarity[np.ix_(skills[:10], pool)].mean(axis=0))
    score = (fixed + np.array([qv.get(k, 0) for k in pool])) * penalty
    return [pool[i] for i in np.argsort(-score, kind="stable")[:50]]


def main() -> None:
    import faiss

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index-dir", "skills", "bge", "adapter", "query", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    index_path = args.index_dir / "index.faiss"
    if hashlib.sha256(index_path.read_bytes()).hexdigest() != INDEX_SHA256:
        raise ValueError("Use the original Qwen CIRR val index")
    with np.load(args.skills, allow_pickle=False) as data:
        ids = data["ids"].tolist()
    lookup = {key: i for i, key in enumerate(ids)}
    expected = ["cirr:img:" + k for k in ids]
    if len(lookup) != 2297 or np.load(index_path.with_name("identifiers.npy")).tolist() != expected:
        raise ValueError("Incompatible CIRR identifiers")
    index = faiss.read_index(str(index_path))
    vectors = index.reconstruct_n(0, len(ids))
    similarity = vectors @ vectors.T
    with args.bge.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    keys = {str(row["query_id"]) for row in rows}
    if len(keys) != 4181 or len(rows) != len(keys):
        raise ValueError("Expected 4181 distinct CIRR val queries")
    skills = load_orders(args.skills, "v2", ids, keys)
    hard = load_orders(args.adapter, "hard_3", ids, keys)
    queries = load_orders(args.query, f"epoch_{args.epoch}", ids, keys)

    predictions = []
    ranks = []
    for row in rows:
        key = str(row["query_id"])
        ref = lookup[row["reference"]]
        bge = [lookup[k] for k in row["image_ids"]]
        if len(bge) != 100:
            raise ValueError(f"{key}: BGE top 100 required")
        hits = fuse(ref, skills[key], queries[key], bge, row["cosine_scores"], hard[key], similarity)
        predictions.append(dict(query_id=key, image_ids=[ids[i] for i in hits], valid_for_submission=False))
        target = lookup[row["target"]]
        ranks.append([key, *(order.index(target) + 1 if target in order[:50] else 51
                             for order in (skills[key], queries[key], hits))])

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "top50.jsonl").open("w", encoding="utf8") as stream:
        for item in predictions:
            print(json.dumps(item), file=stream)
    names = ["skills", "query", "fusion"]
    with (args.out / "ranks.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id", *names])
        writer.writerows(ranks)
    for i, name in enumerate(names, 1):
        values = np.array([row[i] for row in ranks])
        print(name, {k: int((values <= k).sum()) for k in (1, 5, 10, 15, 25, 50)})


if __name__ == "__main__":
    main()
