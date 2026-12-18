"""CIRR validation experiments. No labels used for ranking."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

HERE = Path(__file__).resolve().parent
URL = "https://github.com/qthangus78/dag-cir-4b/releases/download/huy-cirr-20261218/"
HASH = json.loads((HERE / "sha256.json").read_text())


def asset(folder, name, download=False):
    path = folder / name
    if download and not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part")
        urlretrieve(URL + name, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != HASH[name]:
            raise ValueError(f"Corrupt download: {name}")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[name]:
        raise ValueError(f"Wrong asset: {name}")
    return path


def scale(x):
    return (x - x.min(1, keepdims=True)) / np.maximum(np.ptp(x, axis=1, keepdims=True), 1e-12)


def order(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def vote(indices, size):
    v = np.zeros((len(indices), size))
    v[np.arange(len(indices))[:, None], indices] = 1 / (11 + np.arange(indices.shape[1]))
    return v


def retrieve(e4, e2, size):
    v = 2 * vote(e4, size) + vote(e2, size)
    pool = order(v)[:, :50]
    return pool, scale(np.take_along_axis(v, pool, axis=1))


def direct(pool, retrieval, probability, weight=.7):
    return np.take_along_axis(pool, order(weight * retrieval + (1-weight) * scale(probability)), axis=1)


def centered(p):
    p = p.astype(float).clip(1e-7, 1-1e-7)
    logits = np.log(p / (1-p))
    return 1 / (1 + np.exp(logits.mean(1, keepdims=True) - logits))


def fusion(pool, retrieval, e4, e0, hol, clone, swap, bid, cos, p0, p5, size):
    rows = np.arange(len(pool))[:, None]
    adjust = .55 * (vote(e4, size)[rows, pool] - vote(e0, size)[rows, pool])
    base = .4 * retrieval + .6 * hol**1.5 + adjust - clone * (.25 + .15 * swap[:, None])
    gap = np.sort(base)[:, -2:]
    best = pool[np.arange(len(pool)), base.argmax(1)]
    use = ((best != bid[:, 0]) & (pool == bid[:, :1]).any(1)
           & (gap[:, 1]-gap[:, 0] <= .3) & (cos[:, 0]-cos[:, 1] >= .01))
    b = np.zeros((len(pool), size))
    b[rows, bid] = scale(cos)
    selected = np.where(use[:, None], .8*base + .2*b[rows, pool], base)
    delta = centered(p5)**1.5 - centered(p0)**1.5
    hits = pool[:, :, None] == e4[:, None, :5]
    updated = (selected + .3*np.where(use[:, None], .8, 1)*(hits*delta[:, None]).sum(2)).round(6)
    idx = order(updated)
    return np.take_along_axis(pool, idx, 1), np.take_along_axis(updated, idx, 1)


def skills(ranked, values, logits):
    ans = ranked.copy()
    signal = .5 * np.tanh((logits-logits.mean(1, keepdims=True))/2)
    ans[:, :10] = np.take_along_axis(ranked[:, :10], order(values[:, :10]+.075*signal), 1)
    return ans


def replay(z, mode, full=False):
    if full and mode != "a9":
        raise ValueError("Only A9 has full validation scores")
    mask = slice(None) if full else z["pilot"]
    ids, keys = z["ids"], z["keys"][mask]
    e4 = z["e4"][mask]
    pool, ret = retrieve(e4, z["e2"][mask], len(ids))
    if mode == "a9":
        return keys, ids[pool]
    np.testing.assert_array_equal(pool, z["pool"])
    if mode == "direct":
        p = 1 / (1 + np.exp(-np.clip(z["r5"], -80, 80)))
        return keys, ids[direct(pool, ret, p)]
    r, v = fusion(pool, ret, e4, z["e0"], z["hol"], z["clone"], z["swap"],
                  z["bid"], z["cos"], z["p0"], z["p5"], len(ids))
    np.testing.assert_array_equal(r[:, :10], z["skill_ids"])
    return keys, ids[skills(r, v, z["skill"])]


def metrics(keys, ranked, labels):
    truth = {str(x["pairid"]): x["target_hard"] for x in labels}
    hits = ranked == np.array([truth[k] for k in keys])[:, None]
    rank = np.where(hits.any(1), hits.argmax(1)+1, 51)
    hit = rank[:, None] <= [1, 5, 10, 25, 50]
    recall, ap = hit.mean(0), (hit / rank[:, None]).mean(0)
    w = np.array([.3, .2, .2, .15, .15])
    a, b = ap @ w, recall @ w
    return dict(zip(["R1","R5","R10","R25","R50","mAP10","Overall"],
                    [*recall, ap[2], 2*a*b/(a+b) if a+b else 0.]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["fetch", "a9", "direct", "fusion"])
    cli.add_argument("--artifacts", type=Path, default=Path("artifacts/huy18"))
    cli.add_argument("--labels", type=Path)
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    if args.mode == "fetch":
        for file in HASH:
            print(asset(args.artifacts, file, True))
    else:
        with np.load(asset(args.artifacts, "scores.npz"), allow_pickle=False) as scores:
            keys, ranked = replay(scores, args.mode, args.full)
        dest = args.artifacts / f"{args.mode}_{len(keys)}.jsonl"
        with dest.open("w", encoding="utf8") as f:
            for k, row in zip(keys, ranked):
                print(json.dumps(dict(query_id=str(k), image_ids=row.tolist())), file=f)
        print(dest)
        if args.labels:
            print(metrics(keys, ranked, json.loads(args.labels.read_text(encoding="utf8"))))
