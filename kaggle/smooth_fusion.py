"""Add support from look-alike candidates to the final fusion of the 50 + 20 + 20 search. No model and no parameter is added.

A photo gains when V12-D also accepts the candidates that look like it. This helps queries with many correct photos and
hurts queries with only one, so the setting is chosen on the validation queries with five or more correct photos.
PinPoint is scored once after the lock (DR-02).

    python -B kaggle/smooth_fusion.py lock <folder with the validation state>
    python -B kaggle/smooth_fusion.py score
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import gallery_ids
from lora_data import Row, read, save, sha
from score_third_round import CLONE, PENALTY, POOLS, SWAP, TOP

WORK, THIRD = ROOT / "outputs/smooth_fusion", ROOT / "outputs/third_round"
WEIGHT, MANY = 0.8, 5
WIDTHS, SHARES = (0.02, 0.03, 0.05, 0.1), (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def support(bank: np.ndarray, rows: np.ndarray, p_yes: np.ndarray, width: float, batch: int = 100) -> np.ndarray:
    """Mean V12-D score of the other candidates, weighted by how much they look like each photo."""
    import torch

    device, found = "cuda" if torch.cuda.is_available() else "cpu", []
    for at in range(0, len(rows), batch):
        photos = torch.as_tensor(bank[rows[at:at + batch]], device=device).float()
        photos = torch.nn.functional.normalize(photos, dim=-1)
        weight = torch.exp((photos @ photos.transpose(1, 2) - 1) / width)
        weight = weight * ~torch.eye(rows.shape[1], device=device, dtype=torch.bool)
        score = torch.as_tensor(p_yes[at:at + batch], device=device).float()[:, None]
        found.append(((weight * score).sum(2) / weight.sum(2).clamp_min(1e-9)).cpu().numpy())
    return np.concatenate(found).astype(np.float64)


def order(pools: dict[str, np.ndarray], bonus: np.ndarray) -> np.ndarray:
    """Positions of the best 50 photos: the unchanged fusion and near-copy penalty, plus the bonus."""
    cosine = pools["s"]
    low, high = cosine.min(1, keepdims=True), cosine.max(1, keepdims=True)
    scaled = (cosine - low) / np.maximum(high - low, 1e-6)
    copy = np.where(pools["nr"] > CLONE, PENALTY + SWAP * pools["swap"].astype(float)[:, None], 0.0)
    fused = np.round((1 - WEIGHT) * scaled + WEIGHT * pools["p"] - copy + bonus, 6)
    return np.lexsort((-np.round(cosine.astype(np.float64), 6), -fused), axis=1)[:, :TOP]


def lock(state: Path) -> None:
    import pickle

    from sklearn.model_selection import GroupKFold

    from embed_lora_plan import KS, WEIGHTS, overall, paired_gain

    stored = pickle.loads((state / "state.pkl").read_bytes())
    lists = [x[0] for x in pickle.loads((state / "base.pkl").read_bytes())]
    raw, groups = stored["raw"], np.array(stored["groups"])
    rows = np.array([x[0] for x in lists])
    pools = dict(r=rows, s=np.array([x[1] for x in lists], np.float32), nr=np.array([x[2] for x in lists]), swap=np.array(stored["swap"]),
                 p=np.array([[stored["p"][q["query_id"], i] for i in r] for q, r in zip(raw, rows, strict=True)]))
    correct = [{stored["place"][i] for i in q["positive_ids"]} for q in raw]
    count = np.array([len(c) for c in correct])
    hits = np.array([[i in c for i in r] for r, c in zip(rows, correct, strict=True)])
    k, w = np.array(KS), np.array(WEIGHTS)

    def points(bonus: np.ndarray) -> np.ndarray:
        hit = np.take_along_axis(hits, order(pools, bonus), 1).astype(float)
        seen = np.cumsum(hit, 1)
        precision = np.cumsum(hit * seen / np.arange(1, TOP + 1), 1)
        return np.stack([(precision[:, k - 1] / np.minimum(k, count[:, None]) * w).sum(1), (seen[:, k - 1] / count[:, None] * w).sum(1)], 1)

    bank = np.load(state / "G.npy", mmap_mode="r")
    names, values = [], []
    for width in WIDTHS:
        extra = support(bank, rows, pools["p"], width)
        for share in SHARES:
            names.append((width, share))
            values.append(points(share * extra))
    base, many = values[0], np.flatnonzero(count >= MANY)
    table = [overall(v[many]) for v in values]

    def gain(v: np.ndarray, ids: np.ndarray) -> Row:
        return paired_gain(v[ids], base[ids], 1000, 42, list(groups[ids]))

    def pick(ids: np.ndarray) -> int:
        """The smallest share within one standard error of the best one, then the best width at that share."""
        found = [overall(v[ids]) for v in values]
        top = int(np.argmax(found))
        spread = gain(values[top], ids)
        floor = found[top] - (spread["high"] - spread["low"]) / 3.92
        small = min(share for (_, share), v in zip(names, found, strict=True) if v >= floor)
        return max((n for n, (_, share) in enumerate(names) if share == small), key=found.__getitem__)

    best, held = pick(many), base.copy()
    for fit, test in GroupKFold(5).split(many, groups=groups[many]):
        held[many[test]] = values[pick(many[fit])][many[test]]

    width, share = names[best]
    checked = gain(held, many)
    WORK.mkdir(parents=True, exist_ok=True)
    save(WORK / "lock.json", dict(
        locked=bool(share > 0 and checked["gain"] > 0), width=width, share=share, chosen_on=f"validation queries with {MANY}+ correct photos",
        rule="smallest share within one standard error of the best", queries=len(many), base_overall=overall(base), cross_validated=checked, chosen={"many": gain(values[best], many)} | {
            f"{n} correct": gain(values[best], np.flatnonzero(m)) for n, m in {"1": count == 1, "2": count == 2, "3-4": (count > 2) & (count < 5)}.items()},
        whole_validation=gain(values[best], np.arange(len(raw))),
        table={f"{a}/{b}": round(v - table[0], 6) for (a, b), v in zip(names, table, strict=True)}, pinpoint_labels_read=False))
    print((WORK / "lock.json").read_text(encoding="utf-8"))


def pinpoint() -> tuple[dict[str, np.ndarray], list[str], np.ndarray, list[Row]]:
    """The 90 scored photos per query, without any label."""
    from build_pinpoint_reference import DATA
    from score_third_round import RUN, VECTORS, widen
    from wemm_lora_eval import release_queries
    from wemm_v12d_eval import read_scores

    with np.load(POOLS) as z:
        pools = {k: z[k] for k in z.files}
    with np.load(THIRD / "candidates.npz") as z:
        chosen = z["pinpoint"]
        if not np.array_equal(z["pin_ids"], pools["ids"]):
            raise ValueError("Other queries")
    gallery, rows, bank = gallery_ids(), release_queries(DATA / "pinpoint_licensed.parquet"), np.load(VECTORS)
    place = {i: n for n, i in enumerate(gallery)}
    refs = [[place[i] for i in r["reference_ids"]] for r in rows]
    if [r["query_id"] for r in rows] != list(map(str, pools["ids"])):
        raise ValueError("Other query order")
    return widen(pools, chosen, read_scores(RUN / "p_yes_third.jsonl"), gallery, bank, refs), gallery, bank, rows


def ranked(pools: dict[str, np.ndarray], gallery: list[str], bonus: np.ndarray) -> dict[str, list[str]]:
    best = np.take_along_axis(pools["r"], order(pools, bonus), 1)
    return {str(q): [gallery[i] for i in r] for q, r in zip(pools["ids"], best, strict=True)}


def score() -> None:
    from collections import Counter

    from embed_lora_plan import paired_gain
    from full_rounds import LIMIT, voted
    from build_pinpoint_reference import DATA
    from score_full_rounds import RankingsOnly, measure

    locked = read(WORK / "lock.json")
    if locked["locked"] is not True:
        raise ValueError("Validation rejected the setting")
    pools, gallery, bank, rows = pinpoint()
    old = read(THIRD / "third_plain_DO_NOT_SUBMIT.json")
    same = ranked(pools, gallery, np.zeros(pools["p"].shape))
    match = sum(same[q] == old[q] for q in old)
    if match < len(old) * 0.999:
        raise ValueError(f"Without the bonus only {match} of {len(old)} lists match the stored run")
    plain = ranked(pools, gallery, locked["share"] * support(bank, pools["r"], pools["p"], locked["width"]))
    refs = {r["query_id"]: tuple(r["reference_ids"]) for r in rows}
    runs = {"third_plain": old, "third_vote": read(THIRD / "third_vote_DO_NOT_SUBMIT.json"), "smooth_plain": plain, "smooth_vote": voted(plain, rows)}
    for name, ranks in runs.items():
        if set(ranks) != set(refs) or any(len(v) != TOP or len(set(v)) != TOP or set(v) & set(refs[q]) for q, v in ranks.items()):
            raise ValueError(f"Invalid rankings: {name}")
        if name.startswith("smooth"):
            save(WORK / f"{name}_DO_NOT_SUBMIT.json", ranks)
    data, used = RankingsOnly(DATA, for_training=False), Counter(i for r in refs.values() for i in r)
    groups = {"all": list(refs), "one photo": [q for q, r in refs.items() if len(r) == 1 and used[r[0]] <= LIMIT],
              "shared photo": [q for q, r in refs.items() if len(r) == 1 and used[r[0]] > LIMIT], "two photos": [q for q, r in refs.items() if len(r) == 2]}
    report: Row = dict(lock_sha256=sha(WORK / "lock.json"), lists_equal_without_bonus=match, valid_for_submission=False, metrics={}, gains={})
    for group, ids in groups.items():
        found = {name: measure(ids, ranks, data.qrels) for name, ranks in runs.items()}
        report["metrics"][group] = {name: m for name, (m, _) in found.items()}
        report["gains"][group] = {k: paired_gain(found[f"smooth_{k}"][1], found[f"third_{k}"][1], 1000, 42, [refs[q] for q in ids]) for k in ("plain", "vote")}
        for name, (m, _) in found.items():
            print(f"{group:13s}{len(ids):5d} {name:12s}", *(f"{k} {m[k]:.6f}" for k in ("Overall_Score", "mAP@1", "mAP@10", "Recall@10", "mAP@50", "Recall@50")))
        print("  gain", report["gains"][group], flush=True)
    save(WORK / "metrics_local.json", report)


if __name__ == "__main__":
    lock(Path(sys.argv[2])) if sys.argv[1] == "lock" else score()
