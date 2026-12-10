"""Run comparable, isolated CIRR-val pipeline pilots on a small GPU."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard, QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.profiler import SystemProfiler
from src.models.param_auditor import PipelineComplianceAuditor


def save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_source(out: Path) -> None:
    provenance = read(out / "provenance.json")
    if hashlib.sha256((out / "suite.yaml").read_bytes()).hexdigest() != provenance["config_sha256"]:
        raise ValueError("Frozen run config changed")
    for relative, expected in provenance["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed during run: {relative}; start a new run")


def sync() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def select_queries(queries: list[Any], seed: int, limit: int) -> list[Any]:
    ordered = sorted(queries, key=lambda q: hashlib.sha256(
        f"{seed}:{q.query_id}".encode()).hexdigest())
    return ordered if limit == 0 else ordered[:limit]


def top_ids(ids: list[str], scores: np.ndarray, refs: list[str], k: int) -> list[int]:
    excluded = set(refs)
    return [int(i) for i in np.argsort(-scores, kind="stable") if ids[i] not in excluded][:k]


def rrf(rows: list[dict[str, Any]], constant: float, k: int) -> dict[str, Any]:
    scores: dict[str, float] = {}
    for row in rows:
        for rank, image_id in enumerate(row["ids"], 1):
            scores[image_id] = scores.get(image_id, 0.0) + 1 / (constant + rank)
    ids = sorted(scores, key=lambda image_id: (-scores[image_id], image_id))[:k]
    return {"query_id": rows[0]["query_id"], "ids": ids,
            "scores": [scores[i] for i in ids]}


def audit_specs(cfg: dict[str, Any], names: list[str]) -> PipelineComplianceAuditor:
    audit = PipelineComplianceAuditor()
    for name in names:
        s = cfg["models"][name]
        audit.register_component(name, s["id"], s["license"], s["parameters"])
    s = cfg["reranker"]
    audit.register_component("reranker", s["id"], s["license"], s["parameters"])
    return audit


def load_data(path: Path) -> CIRRDataset:
    DatasetSplitGuard.assert_trainable("CIRR", path)
    ds = CIRRDataset(path, split="val", for_training=False)
    DatasetSplitGuard.assert_no_eval_overlap("CIRR/val", [c.image_id for c in ds.corpus])
    return ds


def worker(stage: str, name: str, out: Path) -> None:
    verify_source(out)
    cfg = yaml.safe_load((out / "suite.yaml").read_text(encoding="utf-8"))
    manifest = read(out / "selection.json")
    ds = load_data(Path(manifest["data_dir"]))
    selected = {q.query_id: q for q in ds.queries}
    queries = [selected[q] for q in manifest["query_ids"]]
    # Re-hash input images in each process so the frozen dataset is enforced.
    verify_dataset(ds, manifest["dataset_sha256"])
    if stage == "retrieve":
        from pipeline_lab.adapters import Encoder
        encoder = Encoder(name, cfg["models"][name], cfg["dtype"])
        audit = PipelineComplianceAuditor()
        s = cfg["models"][name]
        audit.register_component(name, s["id"], s["license"], s["parameters"], encoder.model)
        started = time.perf_counter()
        gallery = encoder.images([c.image_path for c in ds.corpus], cfg["image_batch_size"])
        sync()
        offline = time.perf_counter() - started
        ids = [c.image_id for c in ds.corpus]
        # Warm up a selected query; exclude from online timings.
        encoder.query(queries[0].reference_paths, queries[0].modification_text, cfg["text_weight"])
        sync()
        profiler = SystemProfiler()
        profiler.start_session()
        rows = []
        for q in queries:
            sync()
            started = time.perf_counter()
            vector = encoder.query(q.reference_paths, q.modification_text, cfg["text_weight"])
            scores = gallery @ vector
            chosen = top_ids(ids, scores, q.reference_ids, cfg["pool_size"])
            sync()
            elapsed = (time.perf_counter() - started) * 1000
            profiler.record_query(elapsed)
            rows.append({"query_id": q.query_id, "ids": [ids[i] for i in chosen],
                         "scores": [float(scores[i]) for i in chosen]})
        verify_source(out)
        save(out / f"{name}.retrieval.json", {"rows": rows, "audit": audit.to_dict(),
             "indexing_seconds": offline, "profiling": profiler.end_session()})
    else:
        from huggingface_hub import snapshot_download
        from src.models.reranker import CrossModalReranker
        names = cfg["pipelines"][name]
        audit = PipelineComplianceAuditor()
        for model in names:
            for entry in read(out / f"{model}.retrieval.json")["audit"]["components"]:
                audit.add_audited_component(entry)
        spec = cfg["reranker"]
        model_path = snapshot_download(spec["id"], revision=spec["revision"])
        reranker = CrossModalReranker(model_path, dtype=cfg["dtype"],
                    batch_size=spec["batch_size"], allow_fallback=False,
                    min_pixels=spec["min_pixels"], max_pixels=spec["max_pixels"])
        if reranker.using_fallback:
            raise RuntimeError("Fallback forbidden in pipeline lab")
        audit.register_component("reranker", spec["id"], spec["license"],
                                 spec["parameters"], reranker.torch_module)
        source = [read(out / f"{model}.retrieval.json")["rows"] for model in names]
        for model_rows in source:
            if [r["query_id"] for r in model_rows] != manifest["query_ids"]:
                raise ValueError("Incomplete or reordered retrieval rows")
        rows = source[0] if len(source) == 1 else [
            rrf(list(items), cfg["rrf_constant"], cfg["pool_size"]) for items in zip(*source)]
        paths = {c.image_id: c.image_path for c in ds.corpus}
        q0 = queries[0]
        reranker.score_candidates(q0.reference_paths, q0.modification_text, [paths[rows[0]["ids"][0]]])
        sync()
        profiler = SystemProfiler()
        profiler.start_session()
        predictions, raw_scores = [], []
        for q, row in zip(queries, rows):
            if q.query_id != row["query_id"]:
                raise ValueError("Query order mismatch")
            sync()
            started = time.perf_counter()
            probs = reranker.score_candidates(q.reference_paths, q.modification_text,
                                              [paths[i] for i in row["ids"]])
            stage1 = np.asarray(row["scores"], dtype=np.float32)
            stage1 = (stage1 - stage1.min()) / max(float(np.ptp(stage1)), 1e-8)
            fused = (1 - cfg["fusion_alpha"]) * stage1 + cfg["fusion_alpha"] * probs
            order = np.argsort(-fused, kind="stable")
            sync()
            profiler.record_query((time.perf_counter() - started) * 1000, len(probs))
            predictions.append(QueryPrediction(q.query_id, [row["ids"][i] for i in order]))
            raw_scores.append({"query_id": q.query_id, "ids": row["ids"], "probs": probs.tolist()})
            print(f"[{name}] {len(predictions)}/{len(queries)}", flush=True)
        qrels = {q.query_id: ds.qrels[q.query_id] for q in queries}
        metrics = evaluate_predictions(predictions, qrels)
        retrieval_metrics = evaluate_predictions(
            [QueryPrediction(r["query_id"], r["ids"]) for r in rows], qrels)
        verify_source(out)
        save(out / f"{name}.result.json", {"pipeline": name, "query_ids": manifest["query_ids"],
             "selection_sha256": manifest["dataset_sha256"], "metrics": metrics,
             "stage1_metrics": retrieval_metrics, "audit": audit.to_dict(),
             "rerank_profiling": profiler.end_session(), "rerank_scores": raw_scores,
             "predictions": [asdict(p) for p in predictions],
             "model_mode": {"fallback_mode": False, "valid_for_submission": False,
                            "reason": "CIRR validation experiment; no submission export"}})


def dataset_hash(ds: CIRRDataset) -> str:
    h = hashlib.sha256()
    for c in sorted(ds.corpus, key=lambda c: c.image_id):
        h.update(c.image_id.encode())
        h.update(hashlib.sha256(Path(c.image_path).read_bytes()).digest())
    for q in sorted(ds.queries, key=lambda q: q.query_id):
        payload = {"id": q.query_id, "refs": q.reference_ids, "text": q.modification_text,
                   "positive": sorted(ds.qrels[q.query_id].positive_ids)}
        h.update(json.dumps(payload, sort_keys=True).encode())
    return h.hexdigest()


def verify_dataset(ds: CIRRDataset, expected: str) -> None:
    if dataset_hash(ds) != expected:
        raise ValueError("Dataset changed since selection was frozen")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline_lab/suite.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/CIRR")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pipelines", nargs="+", default=["bge", "clipstral", "siglip2", "bge_clipstral"])
    parser.add_argument("--queries", type=int, default=None, help="0 = all val queries")
    parser.add_argument("--smoke", action="store_true", help="Run two queries; never declare a winner")
    parser.add_argument("--plan", action="store_true", help="Print budgets without loading data/models")
    parser.add_argument("--worker", choices=["retrieve", "rerank"], help=argparse.SUPPRESS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.name, args.output_dir)
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for name in args.pipelines:
        budget = audit_specs(cfg, cfg["pipelines"][name])
        print(name, budget.total_parameters, flush=True)
    if args.plan:
        return
    limit = 2 if args.smoke else (cfg["query_limit"] if args.queries is None else args.queries)
    if limit < 0:
        parser.error("--queries must be >= 0")
    ds = load_data(args.data_dir)
    queries = select_queries(ds.queries, cfg["seed"], limit)
    if not queries:
        raise ValueError("No validation queries")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "suite.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    save(out / "selection.json", {"data_dir": str(args.data_dir.resolve()), "split": "val",
         "query_ids": [q.query_id for q in queries], "corpus_count": len(ds.corpus),
         "dataset_sha256": dataset_hash(ds), "smoke": args.smoke})
    provenance = {"hardware": SystemProfiler.get_hardware_info(), "packages": {}, "source_sha256": {}}
    for package in ("torch", "transformers", "numpy", "Pillow", "huggingface-hub"):
        provenance["packages"][package] = importlib.metadata.version(package)
    provenance["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    provenance["config_sha256"] = hashlib.sha256((out / "suite.yaml").read_bytes()).hexdigest()
    provenance["git_status"] = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    for folder in (ROOT / "pipeline_lab", ROOT / "src"):
        for path in folder.rglob("*.py"):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(out / "provenance.json", provenance)
    status: dict[str, str] = {}
    models = list(dict.fromkeys(m for p in args.pipelines for m in cfg["pipelines"][p]))
    for stage, names in (("retrieve", models), ("rerank", args.pipelines)):
        for name in names:
            if stage == "rerank" and any(status.get("retrieve:" + m) != "ok" for m in cfg["pipelines"][name]):
                status[stage + ":" + name] = "blocked by retrieval failure"
                continue
            command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                       "--worker", stage, "--name", name, "--output-dir", str(out)]
            print(f"Running {stage}: {name} (log: {out / (name + '.' + stage + '.log')})", flush=True)
            with (out / f"{name}.{stage}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            status[stage + ":" + name] = "ok" if result.returncode == 0 else f"failed: exit {result.returncode}"
            save(out / "status.json", status)
    results = [read(out / f"{p}.result.json") for p in args.pipelines if status.get("rerank:" + p) == "ok"]
    ranked = sorted(results, key=lambda r: r["metrics"]["mAP@10"], reverse=True)
    complete = len(results) == len(args.pipelines)
    leaders = [r["pipeline"] for r in ranked
               if r["metrics"]["mAP@10"] == ranked[0]["metrics"]["mAP@10"]]
    verify_source(out)
    save(out / "comparison.json", {"status": status, "complete": complete,
         "tied_leaders": leaders if complete and not args.smoke else [],
         "winner_on_this_val_sample": leaders[0] if len(leaders) == 1 and complete and not args.smoke else None,
         "ranking_metric": "mAP@10", "not_evidence_of_pinpoint_quality": True,
         "results": [{k: r[k] for k in ("pipeline", "metrics", "stage1_metrics", "audit")} for r in ranked]})
    print(f"Done: {out / 'comparison.json'}", flush=True)
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
