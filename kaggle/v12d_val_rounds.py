"""Replay V2-D 0.5 + V12-D 1.0 on 50 then 20 validation images, using cached scores."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from embed_lora_plan import overall, paired_gain, points
from lora_data import Row, read
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.stages import fuse_record
from v11_eval import open_pack, text_record
from wemm_lora_eval import open_view
from wemm_lora_plan import settings, shared
from wemm_rounds_eval import FIRST, NEW, pulled, shorten
from wemm_trial import cluster
from wemm_v12d_eval import read_scores

ART = ROOT / "artifacts/kaggle"
ROUNDS = ART / "cs419-wemm-v2d-v12d-rounds/run-v1/wemm_v2d_rounds"
STRENGTH = ART / "cs419-v12d-strength/run-v1/v12d_strength"
V2D = ART / "cs419-wemm-query-lora-v2d/run-v1/wemm_lora_v2d"


def replay() -> tuple[list[Row], list[Any], list[Any], dict[tuple[str, str], float], dict[str, list[str]]]:
    meta = read(ROOT / "outputs/reranker_lora_v11c/packs.json")["eval"]
    val = open_pack(ROOT / meta["path"].replace(chr(92), "/"), meta["sha256"])["val"]
    raw = val["queries"]
    if len(raw) != 1403 or len(val["gallery"]) != 62434:
        raise ValueError("Expected the complete validation split")
    # Unique IDs stand in for file paths. Only vectors are used here.
    ids = {i: i for i in val["files"]}
    queries = [text_record(q, ids, plain=True) for q in raw]
    data = SimpleNamespace(queries=queries, qrels={}, root_dir=ROOT / "data/cir/val",
                           corpus=[SimpleNamespace(image_id=i, image_path=i) for i in val["gallery"]])
    view = open_view(data, {q.query_id: q for q in queries}, ROUNDS / "val_vectors",
                     device="cuda" if torch.cuda.is_available() else "cpu")

    def unit(v: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(v.float(), dim=-1)

    view.gallery = unit(view.gallery)
    view.references = {p: unit(v) for p, v in view.references.items()}
    vectors = unit(torch.from_numpy(np.load(V2D / "val_queries_lora.npy"))).numpy()
    for path in (ART / "cs419-reranker-lora-v12d/run-v1/reranker_v12d/p_yes_v12d.jsonl",
                 ART / "cs419-wemm-v2d-v12d/run-v1/wemm_v2d_v12d/scores_v12d/p_yes_new.jsonl",
                 ROUNDS / "scores_v12d/p_yes_new.jsonl"):
        view.p_yes.update(read_scores(path))
    first = view.search(vectors, FIRST)
    lock = read(ROUNDS / "lock.json")
    if (FIRST, NEW, lock["pull"], lock["cosine"]) != (50, 20, 0.25, "original"):
        raise ValueError("Expected the previous 50 + 20 recipe")
    final = pulled(view, first, vectors, lock["pull"])[lock["cosine"]]
    fused = read(STRENGTH / "ranking_s100_round.json")
    ranks = view.fuse(final, FIRST + NEW)
    mismatches = Counter()
    for r, current in zip(final, ranks, strict=True):
        prev = fused[r.query_id]
        if not set(prev) <= set(r.candidate_ids):
            raise ValueError(f"Cached ranking outside reconstructed pool: {r.query_id}")
        for k in (1, 10, 50):
            mismatches[k] += current[:k] != prev[:k]
    print("Queries with a different order from the saved ranking", dict(mismatches))
    if mismatches[50]:
        raise ValueError("Replay differs from saved ranking")
    return raw, first, final, view.p_yes, fused


def first_hit(ids: list[str], pos: set[str]) -> int:
    return next((n for n, i in enumerate(ids, 1) if i in pos), 0)


def fixed_scale(record: Any) -> Any:
    """Validation ablation only. Clip the added cosines to the first search range before fusion."""
    copy = shorten([record], FIRST + NEW)[0]
    initial = copy.stage1_scores[:FIRST]
    copy.stage1_scores = initial + np.clip(copy.stage1_scores[FIRST:], min(initial), max(initial)).tolist()
    return copy


def errors(q: Row, ids: list[str], probs: dict[str, float], fused: list[str]) -> Counter[str]:
    pos = set(q["positive_ids"])
    neg = set(q.get("hard_negative_ids") or [])
    base = ids[:FIRST]
    reranked = sorted(ids, key=probs.__getitem__, reverse=True)
    a, b, c = (first_hit(group, pos) for group in (base, reranked, fused))
    result = Counter(queries=1, first50_hit=int(bool(a)), new20_only=int(not a and bool(b)),
                     no_hit=int(not b), new20_add_positive=int(bool(pos.intersection(ids[FIRST:]))),
                     first50_top1=int(a == 1), rerank_top1=int(b == 1), fused_top1=int(c == 1))
    result["new20_only_to_top10"] = int(not a and 0 < c <= 10)
    result["new20_only_to_top1"] = int(not a and c == 1)
    result["first1_lost_rerank"] = int(a == 1 and b != 1)
    result["first1_gained_rerank"] = int(a != 1 and b == 1)
    result["rerank1_lost_fusion"] = int(b == 1 and c != 1)
    result["rerank1_gained_fusion"] = int(b != 1 and c == 1)
    result["rerank_out10"] = int(b > 10)
    result["rerank10_lost_fusion"] = int(0 < b <= 10 and not 0 < c <= 10)
    result["rerank10_gained_fusion"] = int(b > 10 and 0 < c <= 10)
    result["fused_out10_with_hit"] = int(bool(b) and not 0 < c <= 10)
    result["fused_top10"] = int(0 < c <= 10)
    result["fused_2to5"] = int(2 <= c <= 5)
    result["top1_known_negative"] = int(fused[0] in neg)
    if b and c != 1:
        delta = probs[fused[0]] - max(probs[i] for i in pos.intersection(ids))
        result["winner_above_positive"] = int(delta > 0)
        result["winner_tied"] = int(delta == 0)
        result["winner_below_positive"] = int(delta < 0)
        result["small_gap_2to5"] = int(2 <= c <= 5 and abs(delta) < 0.1)
    return result


def main() -> None:
    raw, initial, records, scores, fused = replay()
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    cfg, fusion = settings(), shared()["fusion"]
    stages: dict[str, list[tuple[float, float]]] = defaultdict(list)
    predictions: dict[str, list[QueryPrediction]] = defaultdict(list)
    qrels = {}
    recall = []
    for q, r, base in zip(raw, records, initial, strict=True):
        key, pos = q["query_id"], set(q["positive_ids"])
        qrels[key] = RelevanceJudgment(key, pos, set(q["hard_negative_ids"]))
        if key != r.query_id or len(set(r.candidate_ids)) != 70:
            raise ValueError(key)
        recall.append(len(pos.intersection(r.candidate_ids)) / len(pos))
        probs = {i: scores[key, i] for i in r.candidate_ids}
        first = [c.image_id for c in fuse_record(base, probs, fusion, FIRST)]
        fixed = [c.image_id for c in fuse_record(fixed_scale(r), probs, fusion, FIRST)]
        result = errors(q, r.candidate_ids, probs, fused[key])
        result["fixed_scale_hit1"] = int(fixed[0] in pos)
        result["fixed_scale_hit10"] = int(bool(pos.intersection(fixed[:10])))
        result["fixed_scale_rescue1"] = int(first[0] in pos and fused[key][0] not in pos and fixed[0] in pos)
        result["fixed_scale_new1"] = int(fixed[0] in pos and fixed[0] in r.candidate_ids[FIRST:])
        new = set(r.candidate_ids[FIRST:])
        result["new_image_won"] = int(fused[key][0] in new)
        if first[0] in pos and fused[key][0] not in pos:
            result["lost_to_new" if fused[key][0] in new else "lost_to_first50"] = 1
        result["top1_change_within_first50"] = int(fused[key][0] != first[0] and fused[key][0] not in new)
        for label, ranking in (("embedding50", base.candidate_ids), ("fusion50", first),
                               ("v12d_only", sorted(probs, key=probs.__getitem__, reverse=True)),
                               ("fusion50_20", fused[key]), ("fixed_scale50_20", fixed)):
            stages[label].append(points(ranking, pos))
            predictions[label].append(QueryPrediction(key, ranking[:50]))
        for k in (1, 10):
            old = bool(pos.intersection(first[:k]))
            hit = bool(pos.intersection(fused[key][:k]))
            result[f"round2_won_at_{k}"] = int(hit and not old)
            result[f"round2_lost_at_{k}"] = int(old and not hit)
            result[f"new_image_hit_at_{k}"] = int(bool(pos.intersection(r.candidate_ids[FIRST:]).intersection(fused[key][:k])))
        for name in ("all", q["source"]):
            totals[name].update(result)
    print("Recall of scored images", np.mean(recall))
    values = {k: np.array(v) for k, v in stages.items()}
    for label, preds in predictions.items():
        metrics = evaluate_predictions(preds, qrels, precision=6)
        if abs(metrics["Overall_Score"] - overall(values[label])) > 1e-6:
            raise ValueError("Overall mismatch")
        print(label, {k: metrics[k] for k in ("Overall_Score", "mAP@10", "Recall@10", "Recall@50")})
    print("Round 2 gain", paired_gain(values["fusion50_20"], values["fusion50"],
                                      cfg["bootstrap"], cfg["seed"], [cluster(r) for r in records]))
    print("Fixed scale gain over standard 50 + 20",
          paired_gain(values["fixed_scale50_20"], values["fusion50_20"],
                      cfg["bootstrap"], cfg["seed"], [cluster(r) for r in records]))
    print("Fixed scale gain over first round",
          paired_gain(values["fixed_scale50_20"], values["fusion50"],
                      cfg["bootstrap"], cfg["seed"], [cluster(r) for r in records]))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
