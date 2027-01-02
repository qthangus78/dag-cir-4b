"""Score the joined 7,635-query rankings locally. Report only: no setting is chosen from these numbers (DR-02)."""
from __future__ import annotations

from collections import Counter
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import DATA, FULL_OUT
from embed_lora_plan import overall, paired_gain, points
from full_rounds import LIMIT
from lora_data import Row, read, save, sha
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions

EARLIER = ROOT / "outputs/kaggle_runs/wemm_pinpoint_full/export/codabench_submission.zip"   # WeMM + LoRA V10
RUNS = ("plain", "vote_NEEDS_TA")


class RankingsOnly(PinPointEvalDataset):
    """Keep the official reader and evaluation registry without probing 109,600 unneeded JPEGs."""

    def _resolve_path(self, rel_or_id: str) -> str:
        return str(self.root_dir / rel_or_id)


def measure(ids: list[str], ranked: dict[str, list[str]], labels: dict[str, RelevanceJudgment]) -> tuple[Row, np.ndarray]:
    preds = [QueryPrediction(q, ranked[q]) for q in ids]
    metrics = evaluate_predictions(preds, {q: labels[q] for q in ids}, precision=6)
    values = np.array([points(ranked[q], labels[q].positive_ids) for q in ids])
    if abs(overall(values) - metrics["Overall_Score"]) > 1e-6:
        raise ValueError("Official and bootstrap scores disagree")
    return metrics, values


def exported(path: Path) -> dict[str, list[str]]:
    """Rankings of a ZIP file with the IDs of the dataset."""
    text = zipfile.ZipFile(path).read("submission.csv").decode("utf-8")
    return {"query_" + r["input_id"].rsplit(":", 1)[1]: [i.rsplit(":", 1)[1] for i in json.loads(r["image_ids"])]
            for r in csv.DictReader(io.StringIO(text))}


def report(folder: Path = FULL_OUT) -> Row:
    data = RankingsOnly(DATA, for_training=False)
    refs, gallery = {q.query_id: tuple(q.reference_ids) for q in data.queries}, {c.image_id for c in data.corpus}
    ranks = {"wemm_v10": exported(EARLIER)} | {name: read(folder / name / "rankings.json") for name in RUNS}
    for name, ranking in ranks.items():
        if set(ranking) != set(refs):
            raise ValueError(f"Other queries: {name}")
        for q, images in ranking.items():
            if len(images) != 50 or len(set(images)) != 50 or set(images) - gallery or set(images) & set(refs[q]):
                raise ValueError(f"Invalid top 50 for {name}/{q}")
    table = pq.read_table(DATA / "pinpoint_licensed.parquet", columns=["query_id", "query_category"]).to_pydict()
    kind = dict(zip(table["query_id"], table["query_category"], strict=True))
    used = Counter(i for r in refs.values() for i in r)
    share = {q: "two photos" if len(r) == 2 else "shared photo" if used[r[0]] > LIMIT else "one photo" for q, r in refs.items()}
    groups = {"all": list(refs)}
    for q in refs:
        groups.setdefault(share[q], []).append(q)
        groups.setdefault(str(kind[q]), []).append(q)
    result: Row = dict(valid_for_submission=False, queries=len(refs), groups={g: len(ids) for g, ids in groups.items()},
                       rankings_sha256={name: sha(folder / name / "rankings.json") for name in RUNS}, metrics={})
    for g, ids in groups.items():
        found = {name: measure(ids, ranking, data.qrels) for name, ranking in ranks.items()}
        result["metrics"][g] = {name: m | {"gain_over_plain": paired_gain(v, found["plain"][1], 1000, 42, [refs[q] for q in ids])}
                                for name, (m, v) in found.items()}
        for name, m in result["metrics"][g].items():
            print(f"{g:22s}{len(ids):5d} {name:28s}", *(f"{k} {m[k]:.4f}" for k in ("Overall_Score", "mAP@1", "mAP@50", "Recall@10", "Recall@50")),
                  m["gain_over_plain"], flush=True)
    return result


if __name__ == "__main__":
    save(FULL_OUT / "metrics_local.json", report())
