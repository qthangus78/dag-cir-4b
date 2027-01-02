"""Subtract the mean gallery vector before every cosine of the final fusion. No model, parameter or V12-D call is added.

The setting was chosen on the CIRCO validation queries only (outputs/circo_tuning/centered.py). PinPoint labels are read
once, by `score`, after `rank` has written the lists and the lock (DR-02).

    python -B kaggle/centered_fusion.py rank
    python -B kaggle/centered_fusion.py score
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from lora_data import read, save, sha
from smooth_fusion import WORK as SMOOTH, order, pinpoint, support

WORK, TUNED = ROOT / "outputs/centered_fusion", ROOT / "outputs/circo_tuning/centered.json"
WIDTH, SHARE = 0.05, 0.5


def centered(vectors: np.ndarray, mean: np.ndarray) -> np.ndarray:
    moved = vectors.astype(np.float32) - mean
    return moved / np.maximum(np.linalg.norm(moved, axis=-1, keepdims=True), 1e-9)


def unit(vectors: np.ndarray) -> np.ndarray:
    return centered(vectors, np.zeros(vectors.shape[1], np.float32))


def rank() -> None:
    import torch

    from full_rounds import voted
    from score_third_round import POOLS, VECTORS
    from smooth_fusion import ranked

    tuned = read(TUNED)
    if not tuned["adopted"] or tuned["best"] != [1.0, 1.0, True, WIDTH, 0.8]:
        raise ValueError("Other setting on CIRCO")
    pools, gallery, _, rows = pinpoint()
    with np.load(POOLS) as z:
        photos, queries = unit(np.load(VECTORS)), unit(z["v2d"])
    plain = np.einsum("qd,qkd->qk", queries, photos[pools["r"]], optimize=True)
    gap = float(np.abs(plain - pools["s"]).max())
    if gap > 0.005:
        raise ValueError(f"Other query vectors: the cosines differ by {gap}")
    mean = photos.mean(0)
    photos, queries = centered(photos, mean), centered(queries, mean)
    moved = pools | {"s": np.einsum("qd,qkd->qk", queries, photos[pools["r"]], optimize=True).astype(np.float32)}
    lists = ranked(moved, gallery, SHARE * support(photos, pools["r"], pools["p"], WIDTH))
    WORK.mkdir(parents=True, exist_ok=True)
    save(WORK / "centered_plain_DO_NOT_SUBMIT.json", lists)
    save(WORK / "centered_vote_DO_NOT_SUBMIT.json", voted(lists, rows))
    # Photos that the centered first search finds and V12-D has not scored
    place = {i: n for n, i in enumerate(gallery)}
    bank, missing = torch.as_tensor(photos), []
    for at in range(0, len(queries), 256):
        near = torch.as_tensor(queries[at:at + 256]) @ bank.T
        for j, row in enumerate(rows[at:at + 256]):
            near[j, [place[i] for i in row["reference_ids"]]] = -9
        missing += [np.setdiff1d(t, r) for t, r in zip(near.topk(50, 1).indices.numpy(), pools["r"][at:at + 256], strict=True)]
    np.savez_compressed(WORK / "unscored.npz", query=np.repeat(np.arange(len(rows)), [len(m) for m in missing]), photo=np.concatenate(missing))
    save(WORK / "lock.json", dict(width=WIDTH, share=SHARE, weight=0.8, centering=1.0, chosen_on="151 CIRCO validation queries", tuned_sha256=sha(TUNED),
                                  unscored_photos=int(sum(map(len, missing))), cosine_gap=gap, mean_norm=float(np.linalg.norm(mean)), pinpoint_labels_read=False,
                                  rankings={k: sha(WORK / f"centered_{k}_DO_NOT_SUBMIT.json") for k in ("plain", "vote")}))
    print((WORK / "lock.json").read_text(encoding="utf-8"))


def score() -> None:
    from embed_lora_plan import paired_gain
    from build_pinpoint_reference import DATA
    from score_full_rounds import RankingsOnly, measure
    from wemm_lora_eval import release_queries

    locked = read(WORK / "lock.json")
    refs = {r["query_id"]: tuple(r["reference_ids"]) for r in release_queries(DATA / "pinpoint_licensed.parquet")}
    runs = {f"smooth_{k}": read(SMOOTH / f"smooth_{k}_DO_NOT_SUBMIT.json") for k in ("plain", "vote")}
    for k, digest in locked["rankings"].items():
        path = WORK / f"centered_{k}_DO_NOT_SUBMIT.json"
        if sha(path) != digest:
            raise ValueError("The rankings changed after the lock")
        runs[f"centered_{k}"] = read(path)
    for name, lists in runs.items():
        if set(lists) != set(refs) or any(len(v) != 50 or len(set(v)) != 50 or set(v) & set(refs[q]) for q, v in lists.items()):
            raise ValueError(f"Invalid rankings: {name}")
    data = RankingsOnly(DATA, for_training=False)
    report = dict(lock_sha256=sha(WORK / "lock.json"), valid_for_submission=False, metrics={}, gains={})
    for group, ids in {"all": list(refs), "one photo": [q for q, r in refs.items() if len(r) == 1], "two photos": [q for q, r in refs.items() if len(r) == 2]}.items():
        found = {name: measure(ids, lists, data.qrels) for name, lists in runs.items()}
        report["metrics"][group] = {name: m for name, (m, _) in found.items()}
        report["gains"][group] = {k: paired_gain(found[f"centered_{k}"][1], found[f"smooth_{k}"][1], 1000, 42, [refs[q] for q in ids]) for k in ("plain", "vote")}
        for name, (m, _) in found.items():
            print(f"{group:11s}{len(ids):5d} {name:15s}", *(f"{k} {m[k]:.6f}" for k in ("Overall_Score", "mAP@1", "mAP@10", "Recall@10", "Recall@50")))
        print("  gain", report["gains"][group], flush=True)
    save(WORK / "metrics_local.json", report)


if __name__ == "__main__":
    {"rank": rank, "score": score}[sys.argv[1]]()
