"""Score the finished cluster run locally. Report only: every rule was fixed before the labels are read here (DR-02)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import CLUSTER_OUT, DATA, ROUND_BASELINE
from cluster_rounds import LIMIT, PLAN, RESULT, SAMPLE_SHA, SCORES, clusters, digest, vote
from embed_lora_plan import overall, paired_gain
from lora_data import Row, read, save, sha
from score_full_rounds import RankingsOnly, measure

SHARE = {"one": 5641, "two": 1006, "shared": 988}   # queries of each group in the whole release


def tables(run: Row) -> dict[str, dict[str, list[str]]]:
    """Compare the original ranking with voting inside complete reference groups."""
    groups = list(clusters([dict(query_id=q, reference_ids=r) for q, r in run["queries"].items()]).values())
    base = run["rankings"]
    if set(base) != set(run["queries"]):
        raise ValueError("Rankings do not cover the voting sample")
    return {"base": base, "base+vote": vote(base, groups)}


def report(folder: Path = CLUSTER_OUT) -> Row:
    run = read(folder / RESULT)
    if (run["plan"] != PLAN or not run["complete"] or run["labels_read"] or run["fallback_mode"] or run["valid_for_submission"]
            or run["parameters"] > 4_000_000_000 or digest(list(run["queries"])) != SAMPLE_SHA or run["scores_sha256"] != sha(folder / SCORES)):
        raise ValueError("Unexpected or incomplete run")
    data = RankingsOnly(DATA, for_training=False)
    queries, gallery = {q.query_id: q for q in data.queries}, {c.image_id for c in data.corpus}
    if any(list(queries[q].reference_ids) != refs for q, refs in run["queries"].items()):
        raise ValueError("Other reference photos")
    ranks = tables(run)
    for name, ranking in ranks.items():
        for q, images in ranking.items():
            if len(images) != 50 or len(set(images)) != 50 or set(images) - gallery or set(images) & set(queries[q].reference_ids):
                raise ValueError(f"Invalid top 50 for {name}/{q}")
    ids = list(run["queries"])
    groups = {"one": [q for q in ids if len(run["queries"][q]) == 1], "two": [q for q in ids if len(run["queries"][q]) == 2]}
    # Queries with a widely shared photo are not in this sample. No rule here changes them, so the earlier 50 + 20 run stands for them.
    old = {r["query_id"]: r["ranking"] for r in map(json.loads, ROUND_BASELINE.read_text().splitlines())}
    uses: dict[str, int] = {}
    for q in queries.values():
        for i in q.reference_ids:
            uses[i] = uses.get(i, 0) + 1
    shared = [q for q in old if len(queries[q].reference_ids) == 1 and uses[queries[q].reference_ids[0]] > LIMIT]
    fixed = measure(shared, old, data.qrels)[1].mean(axis=0)
    total = sum(SHARE.values())
    # Report the actual sample separately. Only the disjoint strata enter the historical estimate.
    groups["all"] = ids
    result: Row = dict(valid_for_submission=False, run_sha256=sha(folder / RESULT), control=run["control"], shared_queries=len(shared), metrics={})
    values = {name: {g: measure(q, ranking, data.qrels) for g, q in groups.items()} for name, ranking in ranks.items()}
    for name, parts in values.items():
        mean = (sum(SHARE[g] * parts[g][1].mean(axis=0) for g in ("one", "two")) + SHARE["shared"] * fixed) / total
        result["metrics"][name] = {"estimated_full": round(float(overall(mean[None])), 6)} | {
            g: m | {"delta": paired_gain(v, values["base"][g][1], 2000, 42, [tuple(run["queries"][q]) for q in groups[g]])} for g, (m, v) in parts.items()}
        print(f"{name:10s} full~{result['metrics'][name]['estimated_full']:.6f}", {g: (len(groups[g]), result["metrics"][name][g]["Overall_Score"],
              result["metrics"][name][g]["delta"]) for g in groups}, flush=True)
    return result


if __name__ == "__main__":
    save(CLUSTER_OUT / "metrics_local.json", report())
