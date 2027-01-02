"""Replay query routing on CIR validation only, using frozen V12-D rankings."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from embed_lora_plan import overall, paired_gain, points
from lora_data import CONFIGS, Row, read, save, sha
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions
from wemm_lora_v2b import v3_config
from wemm_trial import cluster

VAL = ROOT / "data/cir/val"
RUNS = ROOT / "artifacts/kaggle"
BASE = RUNS / "cs419-wemm-v2d-v12d-rounds/run-v1/wemm_v2d_rounds"
V3 = RUNS / "cs419-wemm-query-lora-v3"
OUT = ROOT / "outputs/wemm_v3_routes"


def load_rankings(path: Path, ids: set[str], gallery: set[str]) -> dict[str, list[str]]:
    rankings = read(path)
    if set(rankings) != ids:
        raise ValueError(f"Validation query mismatch in {path}")
    for qid, photos in rankings.items():
        if len(photos) != 50 or len(set(photos)) != 50 or not gallery.issuperset(photos):
            raise ValueError(f"Invalid top 50 in {path} for {qid}")
    return rankings


def replay(folder: Path | None) -> Row:
    cfg = yaml.safe_load((CONFIGS / "wemm_lora.yaml").read_bytes())
    rules = yaml.safe_load(v3_config())["validation"]
    queries = read(VAL / "queries_val.json")
    labels = {q["query_id"]: RelevanceJudgment(q["query_id"], set(q["positive_ids"]),
              set(q.get("hard_negative_ids", [])), q.get("base_query_id")) for q in queries}
    gallery = {r["image_id"] for r in read(VAL / "corpus_val.json")}
    if (len(queries), len(labels), len(gallery)) != (1403, 1403, 62434):
        raise ValueError("Unexpected validation split")
    multi = np.array([len(q["reference_ids"]) > 1 for q in queries])
    groups = [cluster(SimpleNamespace(**q)) for q in queries]
    files = {"top80": BASE / "ranking_top80.json"}
    expected = {"top80": rules["baseline"]}
    if folder is not None:
        lock = read(folder / "lock.json")
        if not (lock["locked"] and not lock["fallback_mode"] and lock["queries"] == len(queries)
                and lock["reranker"] == "v12d" and lock["strength"] == rules["strength"]
                and lock["photos_scored"] == rules["depth"] and set(lock["overall"]) == {"v2d", "hard_2", "hard_5"}):
            raise ValueError("V3 validation did not finish with the expected settings")
        expected.update(lock["overall"])
        files.update({k: folder / f"ranking_{k}.json" for k in lock["overall"]})
    ranks = {k: load_rankings(p, set(labels), gallery) for k, p in files.items()}
    report: Row = dict(valid_for_submission=False, queries=len(labels), gallery=len(gallery),
                       single=int((~multi).sum()), multi=int(multi.sum()), groups=len(set(groups)),
                       bootstrap=cfg["bootstrap"], seed=cfg["seed"],
                       hashes={k: sha(p) for k, p in files.items()}, results={})
    if folder is not None:
        report["lock"] = lock
        report["baseline_changed"] = sum(ranks["top80"][q] != ranks["v2d"][q] for q in labels)
        for name in ("hard_2", "hard_5"):
            for one, many in (("v2d", name), (name, "v2d")):
                ranks[f"{one}/{many}"] = {qid: ranks[many if use_many else one][qid]
                                         for qid, use_many in zip(labels, multi, strict=True)}
    scores = {}
    for name, ranking in ranks.items():
        predictions = [QueryPrediction(q, ranking[q]) for q in labels]
        metrics = evaluate_predictions(predictions, labels, precision=8)
        values = np.array([points(ranking[q], rel.positive_ids) for q, rel in labels.items()])
        if abs(float(overall(values)) - metrics["Overall_Score"]) > 1e-7:
            raise ValueError(f"Metric mismatch for {name}")
        if name in expected and abs(metrics["Overall_Score"] - expected[name]) > 1e-6:
            raise ValueError(f"Could not reproduce {name}: {metrics['Overall_Score']} vs {expected[name]}")
        if folder is not None and name in lock["overall"]:
            cached = np.load(folder / "points" / f"{name}.npy")
            if cached.shape != values.shape or not np.allclose(cached, values, rtol=0, atol=1e-7):
                raise ValueError(f"Per-query points do not match for {name}")
        scores[name] = values
        report["results"][name] = dict(metrics=metrics, single=float(overall(values[~multi])),
                                       multi=float(overall(values[multi])))
        print(name, metrics["Overall_Score"], flush=True)
    if folder is not None:
        # A router can take at most the larger AP and the larger recall per query.
        # These maxima might belong to different branches. Never export this bound.
        base = scores["v2d"]
        for name in ("hard_2", "hard_5"):
            values = scores[name]
            report["results"][name]["diagnostics"] = dict(
                changed_first=sum(ranks[name][q][0] != ranks["v2d"][q][0] for q in labels),
                changed_points=int(np.any(values != base, axis=1).sum()),
                upper_bound=float(overall(np.maximum(base, values))),
            )
        for name, values in scores.items():
            if name == "top80":
                continue
            refs = ["v2d"] if "/" not in name else name.split("/")
            report["results"][name]["delta"] = {
                ref: paired_gain(values, scores[ref], cfg["bootstrap"], cfg["seed"], groups)
                for ref in refs if ref != name}
    return report


if __name__ == "__main__":
    folders = [p.parent for p in V3.rglob("ranking_v2d.json")]
    if len(folders) != 1:
        raise SystemExit(f"Expected one V3 validation run under {V3}, found {len(folders)}")
    result = replay(folders[0])
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "validation.json", result)
