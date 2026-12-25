"""Score a decoder LoRA on one frozen Visual 1212 shortlist."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from lora_data import Row, read, save, sha
from lora_vision import Cache, Pair, Scorer
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.profiler import SystemProfiler
from src.pipeline.stages import Stage1Record, fuse_record


def ranking(record: Stage1Record, probs: dict[str, float], cfg: dict[str, Any]) -> dict[str, Any]:
    ids = record.candidate_ids
    if len(ids) != 50 or len(set(ids)) != 50 or set(ids) != probs.keys():
        raise ValueError("Missing or duplicate candidate")
    fused = fuse_record(record, probs, cfg, 50)
    return dict(query_id=record.query_id, stage1=ids, rerank=sorted(ids, key=probs.get, reverse=True),
                fusion=[c.image_id for c in fused], candidates=[asdict(c) for c in fused])


def groups_for(data: CIRRDataset) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for r in read(data.root_dir/"queries_val.json"):
        i = r["query_id"]
        n = len(data.qrels[i].positive_ids)
        groups["all"].append(i)
        groups[r["source"]].append(i)
        groups[f"refs_{len(r['reference_ids'])}"].append(i)
        groups["single" if n == 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"].append(i)
        if n > 1:
            groups["multi"].append(i)
    return dict(groups)


class Visual:
    @torch.inference_mode()
    def __init__(self, pipe: Any, root: Path, out: Path, scorer: Scorer, scratch: Path,
                 *, frozen_shortlist: Path | None = None) -> None:
        self.out = out
        out.mkdir(exist_ok=True)
        self.scorer, self.fusion = scorer, pipe.cfg["fusion"]
        data = CIRRDataset(root, split="val", for_training=False)
        self.groups = groups_for(data)
        self.labels, self.records = data.qrels, {}
        counts = [len(self.groups[k]) for k in ("all", "multi", "i-CIR", "MERIT", "FashionIQ")]
        if counts != [1212,613,152,110,120] or len(data.corpus) != 32334:
            raise ValueError("Unexpected Visual 1212 split")
        data.queries.sort(key=lambda q: not q.query_id.startswith("icir:"))
        path = out/"visual_1212_stage1.jsonl"
        if frozen_shortlist is None:
            index = pipe.build_gallery_index(data.corpus)
            start = time.monotonic()
            records = []
            for offset in range(0, len(data.queries), 16):
                batch = data.queries[offset:offset+16]
                vectors = pipe.backbone.encode_queries([(q.reference_paths,q.modification_text) for q in batch], 16)
                records.extend(pipe.run_stage1(q, top_k=50, query_embedding=v)
                               for q, v in zip(batch, vectors, strict=True))
            stage1_seconds = time.monotonic() - start
        else:
            index, stage1_seconds = None, 0.0
            records = [Stage1Record.from_json(line) for line in frozen_shortlist.read_text(encoding="utf-8").splitlines()]
            paths = {item.image_id: item.image_path for item in data.corpus}
            for q, record in zip(data.queries, records, strict=True):
                if record.query_id != q.query_id or record.reference_ids != q.reference_ids:
                    raise ValueError(f"Frozen Visual references differ: {q.query_id}")
                record.reference_paths = q.reference_paths
                record.candidate_paths = [paths[image_id] for image_id in record.candidate_ids]
        keys = {}
        with path.open("w", encoding="utf-8") as stream:
            for q, record in zip(data.queries, records, strict=True):
                if len(set(record.candidate_ids)-set(q.reference_ids)) != 50 or q.query_id in self.records:
                    raise ValueError(q.query_id)
                for p in record.reference_paths + record.candidate_paths:
                    keys[scorer.keys.setdefault(p, p)] = None
                self.records[q.query_id] = record
                stream.write(record.to_json()+"\n")
        gallery = dict(index=index, stage1_seconds=stage1_seconds, shortlist=sha(path))
        if frozen_shortlist is not None:
            gallery["source_shortlist_sha256"] = sha(frozen_shortlist)
        save(out/"gallery.json", gallery)
        self.cache = Cache(scratch/"visual_cache", scorer.cfg, list(keys))

    def metrics(self, ids: list[str], rows: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for method in ("stage1", "rerank", "fusion"):
            predictions = [QueryPrediction(i, rows[i][method]) for i in ids]
            result[method] = evaluate_predictions(predictions, {i: self.labels[i] for i in ids}, precision=6)
        if len({m["Recall@50"] for m in result.values()}) != 1:
            raise ValueError("Recall@50 changed after reordering")
        return result

    @torch.inference_mode()
    def run(self, name: str, ids: list[str], deadline: float, budget: int, limit: int) -> dict[str, Any]:
        start = time.monotonic()
        self.scorer.model.eval()
        profiler = SystemProfiler()
        profiler.start_session()
        rows: dict[str, Any] = {}
        with (self.out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for offset in range(0, len(ids), 4):
                if time.monotonic() >= deadline:
                    break
                subset = ids[offset:offset+4]
                batch_start = time.monotonic()
                pairs = []
                for i in subset:
                    record = self.records[i]
                    pairs.extend(Pair((i, cid), (*record.reference_paths, path), record.canonical_text)
                                 for cid, path in zip(record.candidate_ids, record.candidate_paths, strict=True))
                scores: dict[str, dict[str, float]] = defaultdict(dict)
                for chunk, logits, _, _ in self.scorer.score(pairs, self.cache, budget, limit):
                    for pair, prob in zip(chunk, logits.sigmoid().tolist(), strict=True):
                        scores[pair.key[0]][pair.key[1]] = prob
                for i in subset:
                    rows[i] = ranking(self.records[i], scores[i], self.fusion)
                    if self.scorer.cfg.get("rank_weight") is not None:
                        rows[i]["p_yes"] = scores[i]
                    stream.write(json.dumps(rows[i], allow_nan=False) + "\n")
                amortized_ms = 1000 * (time.monotonic()-batch_start) / len(subset)
                for _ in subset:
                    profiler.record_query(amortized_ms, 50)
                if offset % 100 == 0:
                    print(name, len(rows), "/", len(ids), flush=True)
        report: dict[str, Any] = {"count": len(rows), "planned": len(ids), "complete": len(ids) == len(rows),
                                  "seconds": time.monotonic()-start,
                                  "amortized_rerank_fusion_batch4": profiler.end_session()}
        for key, group in self.groups.items():
            if group and set(group) <= rows.keys():
                report[key] = self.metrics(group, rows)
        save(self.out / f"{name}.json", report)
        print(name, report.get("all", {}).get("fusion"), flush=True)
        return report


def collect(path: Path, ids: list[str]) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [r["query_id"] for r in rows] != ids or len(set(ids)) != len(ids):
        raise ValueError(f"Incomplete or duplicate predictions in {path}")
    return {r["query_id"]: r for r in rows}


def breakdown(val: Visual, ids: list[str], rows: Row) -> Row:
    metrics = val.metrics(ids, rows)
    total = covered = promoted = top10 = 0
    for i in ids:
        gt = val.labels[i].positive_ids
        total += len(gt)
        covered += len(gt.intersection(rows[i]["stage1"]))
        found = gt.intersection(rows[i]["fusion"][:10])
        top10 += len(found)
        promoted += len(found.difference(rows[i]["stage1"][:10]))
    return dict(metrics, count=len(ids), target_coverage_at_50=covered/total,
                target_fraction_at_10=top10/total, newly_promoted=promoted,
                top10_given_shortlist=top10/covered if covered else None)


def score(val: Visual, name: str, ids: list[str], deadline: float, summary: Row) -> Row | None:
    cfg = val.scorer.cfg
    val.scorer.eval_started = time.monotonic()
    val.scorer.completed, val.scorer.eval_size = 0, len(ids)
    report = val.run(name, ids, deadline, cfg["tokens"], cfg["max_pairs"])
    path = val.out/f"{name}.jsonl"
    summary["evaluation"][name] = dict(count=report["count"], complete=report["complete"],
                                        seconds=report["seconds"], sha256=sha(path))
    save(val.out.parent/"summary.json", summary)
    return collect(path, ids) if report["complete"] else None
