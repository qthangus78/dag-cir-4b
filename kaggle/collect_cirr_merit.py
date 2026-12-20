"""Validate both CIRR halves, replay fusion and pool per-query metrics."""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.evaluation.condition_replay import compare, per_query_ap, paired_bootstrap
from src.pipeline.stages import Stage1Record, fuse_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bce-mix", action="store_true")
    mix = parser.parse_args().bce_mix
    root = ROOT / "outputs/cirr_lora"
    output = ROOT / "outputs/bce_mix" if mix else root
    pool = root / "source/cirr_condition_compare/stage1.jsonl"
    sha = hashlib.sha256(pool.read_bytes()).hexdigest()
    source = [Stage1Record.from_json(line) for line in pool.read_text(encoding="utf-8").splitlines()]
    fusion = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_text())["fusion"]
    names = tuple(f"bce_mix_{p}" for p in (0, 5, 10, 20)) if mix else ("base", "pairwise", "hybrid", "bce")
    preds: dict[str, list[QueryPrediction]] = {n: [] for n in names}
    raw: dict[str, list[QueryPrediction]] = {n: [] for n in names}
    original = json.loads((pool.parent / "run.json").read_text())
    for filename, field in (("captions/cap.rc2.val.json", "val_captions_sha256"),
                            ("image_splits/split.rc2.val.json", "gallery_split_sha256")):
        if hashlib.sha256((root / "val" / filename).read_bytes()).hexdigest() != original[field]:
            raise ValueError(f"Incorrect CIRR annotation file: {filename}")
    qrels = CIRRDataset(root / "val", split="val", for_training=False).qrels
    seen: set[str] = set()
    latency: dict[str, list[float]] = {n: [] for n in names}
    peak = dict.fromkeys(names, 0.)
    runs = []
    for shard in range(2):
        directory = output / f"results/{shard}/cirr_merit"
        run = json.loads((directory / "run.json").read_text())
        targets = json.loads((directory / "targets.json").read_text())
        rows = source[shard::2]
        if (run["shard"] != shard or run["pool_sha256"] != sha or run["fallback_mode"]
                or run["queries"] != len(rows) or "RTX PRO 6000" not in run["gpu"].upper()
                or set(targets) != {r.query_id for r in rows} or targets.keys() & seen):
            raise ValueError("Shard, query IDs or device mismatch")
        runs.append(run)
        for key, ids in targets.items():
            if len(ids) != 1 or set(ids) != qrels[key].positive_ids:
                raise ValueError("Unexpected CIRR target")
            seen.add(key)
        for name in names:
            info = run["methods"][name]
            if not info["audit"]["compliant"]:
                raise ValueError("Failed parameter audit")
            peak[name] = max(peak[name], info["peak_gib"])
            with (directory / f"{name}.jsonl").open(encoding="utf-8") as stream:
                for r, line in zip(rows, stream, strict=True):
                    data = json.loads(line)
                    probs = data["probs"]
                    if (r.query_id != data["query_id"] or list(probs) != r.candidate_ids
                            or not all(0 <= p <= 1 for p in probs.values())):
                        raise ValueError("Candidate set or score mismatch")
                    ranking = [c.image_id for c in fuse_record(r, probs, fusion, 50)]
                    if ranking != data["ranking"]:
                        raise ValueError("Fusion replay mismatch")
                    preds[name].append(QueryPrediction(r.query_id, ranking))
                    raw[name].append(QueryPrediction(r.query_id, sorted(probs, key=probs.get, reverse=True)))
                    latency[name].append(data["ms"])
    if len(qrels) != 4181 or seen != qrels.keys() or any(
        runs[0][k] != runs[1][k] for k in ("adapters", "source_sha256")
    ):
        raise ValueError("Incompatible runs")
    preds["stage1"] = [QueryPrediction(r.query_id, r.candidate_ids) for r in source]
    result = {}
    for label, rankings in (("fused", preds), ("verifier", raw)):
        metrics = compare(rankings, qrels, {"all": set(qrels)}, baseline=names[0])["all"]["rankings"]
        result[label] = metrics
        for name, row in metrics.items():
            m = row["metrics"]
            print(label, name, {k: m[k] for k in ("mAP@10", "Recall@10", "Overall_Score")},
                  row.get(f"vs_{names[0]}_AP@10", {}), flush=True)
    result["timing"] = {n: dict(mean_ms=float(np.mean(t)), p95_ms=float(np.percentile(t, 95)),
                               peak_gib=peak[n]) for n, t in latency.items()}
    print(result["timing"])
    aps = {n: per_query_ap(preds[n], qrels, 10) for n in names}
    result["between_adapters"] = {a + "_vs_" + b: paired_bootstrap(aps[b], aps[a])
                                  for a, b in combinations(names[1:], 2)}
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
