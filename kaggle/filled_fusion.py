"""Let photos outside the 90 scored ones enter the centered fusion, with a V12-D score estimated from scored look-alikes.

No model, parameter or V12-D call is added. The setting was chosen on the CIRCO validation queries only
(outputs/circo_tuning/beyond.py). PinPoint labels are read once, by `score`, after `rank` has written the lock (DR-02).

    python -B kaggle/filled_fusion.py check <folder with the validation state>
    python -B kaggle/filled_fusion.py rank
    python -B kaggle/filled_fusion.py score
"""
from __future__ import annotations

from pathlib import Path
import pickle
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from centered_fusion import SHARE, WIDTH, WORK as CENTERED
from lora_data import read, save, sha
from score_third_round import CLONE, PENALTY, SWAP

WORK, TUNED = ROOT / "outputs/filled_fusion", ROOT / "outputs/circo_tuning/beyond.json"
WEIGHT, NEW, PULL = 0.8, 150, 0.5
FLOOR, TRUST = 0.4, 0.75
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def unit(v: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(v, dim=-1)


class Filled:
    """Vectors of one gallery, plain and centered."""

    def __init__(self, photos: np.ndarray, queries: np.ndarray) -> None:
        plain = unit(torch.as_tensor(np.asarray(photos), device=DEVICE).float())
        mean = plain.mean(0)
        self.queries = unit(unit(torch.as_tensor(queries, device=DEVICE).float()) - mean)
        self.centered, self.plain = unit(plain - mean).half(), plain.half()

    def best(self, n: int, rows: np.ndarray, p_yes: np.ndarray, refs: torch.Tensor, blocked: list[int], swap: bool) -> tuple[list[int], list[int]]:
        """The top 50 without and with the added photos."""
        r = torch.as_tensor(np.asarray(rows, np.int64), device=DEVICE)
        x = torch.as_tensor(p_yes, device=DEVICE).float()
        q, v = self.queries[n], self.centered[r].float()

        def copies(ids: torch.Tensor) -> torch.Tensor:
            return ((self.plain[ids].float() @ refs.T).amax(1) > CLONE) * (PENALTY + SWAP * swap)

        cosine = v @ q
        low, span = cosine.min(), (cosine.max() - cosine.min()).clamp_min(1e-6)
        near = torch.exp((v @ v.T - 1) / WIDTH).fill_diagonal_(0)
        now = (1 - WEIGHT) * (cosine - low) / span + WEIGHT * x - copies(r) + SHARE * (near @ x) / near.sum(1).clamp_min(1e-9)
        found = self.centered @ unit(q + PULL * unit(x @ v)).half()
        found[r] = -9
        found[blocked] = -9
        new = found.topk(NEW).indices
        u = self.centered[new].float()
        near = torch.exp((u @ v.T - 1) / WIDTH)
        guess = (near @ x) / (near.sum(1) + np.exp((FLOOR - 1) / WIDTH))
        added = (1 - WEIGHT) * (u @ q - low) / span + TRUST * (WEIGHT + SHARE) * guess - copies(new)
        both = torch.cat([r, new])
        return r[torch.argsort(-now, stable=True)[:50]].tolist(), both[torch.argsort(-torch.cat([now, added]), stable=True)[:50]].tolist()


def check(state: Path) -> None:
    from embed_lora_plan import KS, WEIGHTS, overall, paired_gain

    st = pickle.loads((state / "state.pkl").read_bytes())
    lists = [x[0][0] for x in pickle.loads((state / "base.pkl").read_bytes())]
    raw, place = st["raw"], st["place"]
    engine = Filled(np.load(state / "G.npy"), np.asarray(st["Q"]["v2d"]))
    bank = unit(torch.as_tensor(np.asarray(st["RV"]), device=DEVICE).float()).half().float()
    k, w = np.array(KS), np.array(WEIGHTS)
    points = np.zeros((2, len(raw), 2))
    for n, q in enumerate(raw):
        good = {place[i] for i in q["positive_ids"]}
        blocked = [place[i] for i in q["reference_ids"] if i in place]
        for j, top in enumerate(engine.best(n, lists[n], np.array([st["p"][q["query_id"], i] for i in lists[n]]), bank[st["refs"][n]], blocked, bool(st["swap"][n]))):
            hit = np.array([i in good for i in top], float)
            seen = hit.cumsum()
            precision = (hit * seen / np.arange(1, 51)).cumsum()
            points[j, n] = (precision[k - 1] / np.minimum(k, len(good)) * w).sum(), (seen[k - 1] / len(good) * w).sum()
    source, count = np.array([q["source"] for q in raw]), np.array([len(q["positive_ids"]) for q in raw])
    groups = np.array([str(g) for g in st["groups"]])
    report = {}
    for name, mask in {"CIRCO": source == "CIRCO", "5+ other": (count > 4) & (source != "CIRCO"), "3+ other": (count > 2) & (source != "CIRCO"), "one correct": count == 1, "all": count > 0}.items():
        ids = np.flatnonzero(mask)
        report[name] = dict(queries=len(ids), before=overall(points[0][ids]), after=overall(points[1][ids])) | paired_gain(points[1][ids], points[0][ids], 1000, 42, list(groups[ids]))
        print(name, {a: round(float(b), 5) for a, b in report[name].items() if isinstance(b, (int, float))}, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    save(WORK / "validation.json", report)


def rank() -> None:
    from full_rounds import voted
    from score_third_round import POOLS, VECTORS
    from smooth_fusion import pinpoint

    tuned = read(TUNED)["fill rocchio"]
    if not tuned["adopted"] or tuned["best"] != str((FLOOR, TRUST)):
        raise ValueError("Other setting on CIRCO")
    pools, gallery, bank, rows = pinpoint()
    place = {i: n for n, i in enumerate(gallery)}
    with np.load(POOLS) as z:
        engine = Filled(bank, z["v2d"])
    before, after = {}, {}
    for n, row in enumerate(rows):
        blocked = [place[i] for i in row["reference_ids"]]
        a, b = engine.best(n, pools["r"][n], pools["p"][n], engine.plain[blocked].float(), blocked, bool(pools["swap"][n]))
        before[row["query_id"]], after[row["query_id"]] = [gallery[i] for i in a], [gallery[i] for i in b]
    old = read(CENTERED / "centered_plain_DO_NOT_SUBMIT.json")
    shared = float(np.mean([len(set(before[q]) & set(old[q])) for q in old]))
    if shared < 49.9:
        raise ValueError(f"Without the new photos only {shared} of 50 photos match the 27.70 run")
    WORK.mkdir(parents=True, exist_ok=True)
    save(WORK / "filled_plain_DO_NOT_SUBMIT.json", after)
    save(WORK / "filled_vote_DO_NOT_SUBMIT.json", voted(after, rows))
    save(WORK / "lock.json", dict(floor=FLOOR, trust=TRUST, pull=PULL, new=NEW, chosen_on="151 CIRCO validation queries", tuned_sha256=sha(TUNED), pinpoint_labels_read=False,
                                  photos_shared_without_fill=shared, identical_without_fill=sum(before[q] == old[q] for q in old),
                                  new_photos_per_query=float(np.mean([len(set(after[q]) - {gallery[i] for i in pools["r"][n]}) for n, q in enumerate(after)])),
                                  rankings={k: sha(WORK / f"filled_{k}_DO_NOT_SUBMIT.json") for k in ("plain", "vote")}))
    print((WORK / "lock.json").read_text(encoding="utf-8"))


def score() -> None:
    from embed_lora_plan import paired_gain
    from build_pinpoint_reference import DATA
    from score_full_rounds import RankingsOnly, measure
    from wemm_lora_eval import release_queries

    refs = {r["query_id"]: tuple(r["reference_ids"]) for r in release_queries(DATA / "pinpoint_licensed.parquet")}
    data, report = RankingsOnly(DATA, for_training=False), dict(lock_sha256=sha(WORK / "lock.json"), valid_for_submission=False)
    for k, digest in read(WORK / "lock.json")["rankings"].items():
        path = WORK / f"filled_{k}_DO_NOT_SUBMIT.json"
        lists = read(path)
        if sha(path) != digest or set(lists) != set(refs) or any(len(set(v)) != 50 or len(v) != 50 or set(v) & set(refs[q]) for q, v in lists.items()):
            raise ValueError(f"Invalid rankings: {k}")
        new, old = measure(list(refs), lists, data.qrels), measure(list(refs), read(CENTERED / f"centered_{k}_DO_NOT_SUBMIT.json"), data.qrels)
        report[k] = dict(before=old[0], after=new[0], gain=paired_gain(new[1], old[1], 1000, 42, list(refs.values())))
        for name, m in (("before", old[0]), ("after", new[0])):
            print(f"{k:6s}{name:7s}", *(f"{a} {m[a]:.6f}" for a in ("Overall_Score", "mAP@1", "mAP@10", "Recall@10", "Recall@50")))
        print("  gain", report[k]["gain"], flush=True)
    save(WORK / "metrics_local.json", report)


if __name__ == "__main__":
    check(Path(sys.argv[2])) if sys.argv[1] == "check" else {"rank": rank, "score": score}[sys.argv[1]]()
