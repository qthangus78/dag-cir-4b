"""Rank PinPoint with 50 + 20 + 20 photos and score it locally. Report only: no setting is chosen from these numbers (DR-02).

    python -B kaggle/score_third_round.py
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import DATA, FULL_OUT, V2D_VECTORS, gallery_ids
from embed_lora_plan import paired_gain
from full_rounds import LIMIT, voted
from lora_data import Row, read, save, sha
from score_full_rounds import RankingsOnly, measure
from wemm_lora_eval import release_queries
from wemm_v12d_eval import read_scores

WORK, RUN = ROOT / "outputs/third_round", ROOT / "artifacts/kaggle/cs419-third-round/run-v1/third_round/pinpoint_DO_NOT_SUBMIT"
VECTORS = V2D_VECTORS / "gallery.npy"
POOLS = WORK / "pinpoint_pools_EVAL_ONLY.npz"
WEIGHT = 0.8
CLONE, PENALTY, SWAP, TOP = 0.965, 0.25, 0.15, 50


def order(cosine: np.ndarray, p_yes: np.ndarray, near: np.ndarray, swap: bool) -> list[int]:
    """Rank with the fixed 20/80 fusion, near-copy penalty and cosine tie-break."""
    scaled = (cosine - cosine.min()) / max(cosine.max() - cosine.min(), 1e-6)
    penalty = np.where(near > CLONE, PENALTY + (SWAP if swap else 0.0), 0.0)
    fused = np.round((1 - WEIGHT) * scaled + WEIGHT * p_yes - penalty, 6)
    return sorted(range(len(cosine)), key=lambda i: (fused[i], round(float(cosine[i]), 6)), reverse=True)[:TOP]


def rankings(pools: dict[str, np.ndarray], gallery: list[str]) -> dict[str, list[str]]:
    result = {}
    for n, query in enumerate(pools["ids"]):
        best = order(pools["s"][n], pools["p"][n], pools["nr"][n], bool(pools["swap"][n]))
        result[str(query)] = [gallery[pools["r"][n, i]] for i in best]
    return result


def widen(pools: dict[str, np.ndarray], rows: np.ndarray, scores: dict[tuple[str, str], float], gallery: list[str],
          vectors: np.ndarray, refs: list[list[int]]) -> dict[str, np.ndarray]:
    """The pools with the new photos, all with the cosines of the original query."""
    bank = vectors.astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    cosine = np.stack([bank[r] @ v for r, v in zip(rows, pools["v2d"], strict=True)])
    near = np.stack([(bank[r] @ bank[x].T).max(axis=1) for r, x in zip(rows, refs, strict=True)])
    p_yes = np.array([[scores[str(q), gallery[i]] for i in r] for q, r in zip(pools["ids"], rows, strict=True)])
    return pools | dict(r=np.hstack([pools["r"], rows]), s=np.hstack([pools["s"], cosine]), nr=np.hstack([pools["nr"], near]),
                        p=np.hstack([pools["p"], p_yes]))


def main() -> None:
    locked, run = read(WORK / "lock.json"), read(RUN / "run.json")
    if (not run["complete"] or run["labels_read"] or run["fallback_mode"] or run["scores_sha256"] != sha(RUN / "p_yes_third.jsonl")
            or locked["weight_v12d"] != WEIGHT or run["parameters"] > 4_000_000_000):
        raise ValueError("Incomplete run or another lock")
    with np.load(POOLS) as z:
        pools = {k: z[k] for k in z.files}
    with np.load(WORK / "candidates.npz") as z:
        chosen, queries = z["pinpoint"], z["pin_ids"]
    if not np.array_equal(queries, pools["ids"]):
        raise ValueError("Other queries")
    gallery, rows = gallery_ids(), release_queries(DATA / "pinpoint_licensed.parquet")
    if [r["query_id"] for r in rows] != queries.tolist():
        raise ValueError("Other query order")
    place, refs = {i: n for n, i in enumerate(gallery)}, {r["query_id"]: tuple(r["reference_ids"]) for r in rows}
    wide = widen(pools, chosen, read_scores(RUN / "p_yes_third.jsonl"), gallery, np.load(VECTORS), [[place[i] for i in r["reference_ids"]] for r in rows])
    plain = rankings(wide, gallery)
    runs = {"base_plain": read(FULL_OUT / "plain/rankings.json"), "base_vote": read(FULL_OUT / "vote_NEEDS_TA/rankings.json"),
            "third_plain": plain, "third_vote": voted(plain, rows)}
    for name, ranks in runs.items():
        if set(ranks) != set(refs) or any(len(v) != 50 or len(set(v)) != 50 or set(v) & set(refs[q]) for q, v in ranks.items()):
            raise ValueError(f"Invalid rankings: {name}")
        if name.startswith("third"):
            save(WORK / f"{name}_DO_NOT_SUBMIT.json", ranks)
    data, used = RankingsOnly(DATA, for_training=False), Counter(i for r in refs.values() for i in r)
    groups = {"all": list(refs), "one photo": [q for q, r in refs.items() if len(r) == 1 and used[r[0]] <= LIMIT],
              "shared photo": [q for q, r in refs.items() if len(r) == 1 and used[r[0]] > LIMIT], "two photos": [q for q, r in refs.items() if len(r) == 2]}
    report: Row = dict(lock_sha256=sha(WORK / "lock.json"), mean_gap=run["mean_gap"], valid_for_submission=False, metrics={}, gains={})
    for group, ids in groups.items():
        found = {name: measure(ids, ranks, data.qrels) for name, ranks in runs.items()}
        report["metrics"][group] = {name: m for name, (m, _) in found.items()}
        report["gains"][group] = {k: paired_gain(found[f"third_{k}"][1], found[f"base_{k}"][1], 1000, 42, [refs[q] for q in ids]) for k in ("plain", "vote")}
        for name, (m, _) in found.items():
            print(f"{group:13s}{len(ids):5d} {name:12s}", *(f"{k} {m[k]:.6f}" for k in ("Overall_Score", "mAP@1", "mAP@10", "Recall@10", "mAP@50", "Recall@50")))
        print("  gain", report["gains"][group], flush=True)
    save(WORK / "metrics_local.json", report)


if __name__ == "__main__":
    main()
