"""Check a saved CIRR S1 and Qwen8B review archive without launching jobs."""
from __future__ import annotations

from collections import Counter
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

from cir_s1_mining import (
    DEPTH, QUERY_COUNT, RERANKER_MODEL, RERANKER_REVISION, RERANK_SLOTS, S1_LIMIT, S1_SLOTS, score_pool,
)


def verify_zip(path: Path, s1: dict) -> dict:
    with ZipFile(path) as archive:
        with archive.open("manifest.json") as stream:
            report = json.load(stream)
        if report["s1"] != s1 or report["valid_for_submission"] or report["train_eligible"]:
            raise ValueError("Review ZIP has unexpected S1 provenance or eligibility")
        components = report["reranker_audit"]["components"]
        if (report["reranker_revision"] != RERANKER_REVISION or len(components) != 1
                or components[0]["model_name"] != RERANKER_MODEL or components[0]["counted_mode"] != "exact_pytorch"):
            raise ValueError("Review ZIP does not contain scores from the pinned reranker")
        tables = {}
        for name in ("queries", "reranked_top20", "candidates"):
            with archive.open(f"{name}.jsonl") as stream:
                tables[name] = [json.loads(line) for line in stream]
        with archive.open("candidates.csv") as stream:
            csv_rows = list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8", newline="")))
        json_as_csv = [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)
                        for key, value in row.items()} for row in tables["candidates"]]
    expected = {"queries": QUERY_COUNT, "reranked_top20": QUERY_COUNT, "candidates": QUERY_COUNT * (RERANK_SLOTS + S1_SLOTS)}
    if {name: len(table) for name, table in tables.items()} != expected or csv_rows != json_as_csv:
        raise ValueError("Review ZIP has mismatched row counts or CSV/JSONL contents")
    if len({row["base_query_id"] for row in tables["queries"]}) != QUERY_COUNT:
        raise ValueError("Review ZIP contains duplicate queries")

    slots = RERANK_SLOTS + S1_SLOTS
    branches: Counter[str] = Counter()
    anchors = 0
    for offset, (query, pool) in enumerate(zip(tables["queries"], tables["reranked_top20"], strict=True)):
        candidates = pool.pop("candidates")
        if pool != query or query["source"] != "cirr" or query["split"] != "train":
            raise ValueError("Review ZIP contains an unexpected query or split")
        ordered = sorted(candidates, key=lambda item: item["s1_rank"])
        ranked, selected = score_pool(ordered, [item["rerank_score"] for item in ordered])
        expected_selection = [{**query, **item, "train_eligible": False} for item in selected]
        if (ranked != candidates or expected_selection != tables["candidates"][offset * slots:(offset + 1) * slots]
                or any(item["image_id"] in query["reference_ids"]
                       or item["is_official_anchor"] != (item["image_id"] == query["anchor_positive"])
                       for item in ranked)):
            raise ValueError(f"Incorrect shortlist for {query['base_query_id']}")
        branches.update(row["selection_branch"] for row in selected)
        anchors += sum(row["is_official_anchor"] for row in selected)
    if (report["query_count"], report["reranked_count"], report["selected_count"], report["s1_selection_depth"]) != (
        QUERY_COUNT, QUERY_COUNT * DEPTH, expected["candidates"], S1_LIMIT
    ):
        raise ValueError("Review manifest counts do not match the verified tables")
    return {"queries": QUERY_COUNT, "reranked_pairs": QUERY_COUNT * DEPTH,
            "selected_pairs": expected["candidates"], "by_branch": dict(branches), "selected_official_anchors": anchors}
