"""Run comparable, isolated CIRR-val pipeline pilots on a small GPU."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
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
from pipeline_lab.progress import run_streamed, show_progress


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
        audit.register_component(name, s["id"], s["license"], s["parameters"], dtype=cfg["dtype"])
    s = cfg["reranker"]
    audit.register_component("reranker", s["id"], s["license"], s["parameters"], dtype=cfg["dtype"])
    return audit


def load_data(path: Path) -> CIRRDataset:
    DatasetSplitGuard.assert_trainable("CIRR", path)
    ds = CIRRDataset(path, split="val", for_training=False)
    DatasetSplitGuard.assert_no_eval_overlap("CIRR/val", [c.image_id for c in ds.corpus])
    return ds


def rerank_mixed(reranker: Any, queries: list[Any], rows: list[dict[str, Any]],
                 paths: dict[str, str], cfg: dict[str, Any], out: Path, name: str
                 ) -> tuple[list[QueryPrediction], list[dict[str, Any]], dict[str, Any]]:
    from pipeline_lab.batching import calibrate, scored_batches
    policy = cfg['reranker']['batch_policy']
    items = [(qi, ci) for qi, row in enumerate(rows) for ci in range(len(row['ids']))]

    def score(chunk: list[tuple[int, int]]) -> np.ndarray:
        reranker.batch_size = len(chunk)
        values = reranker.score_pairs([(queries[qi].reference_paths, queries[qi].modification_text,
                                        paths[rows[qi]['ids'][ci]]) for qi, ci in chunk])
        sync()
        if len(values) != len(chunk) or not np.isfinite(values).all():
            raise ValueError('Invalid mixed-query scores')
        return values

    calibration = calibrate(items, policy, score,
                            lambda report: save(out / f'{name}.batch_calibration.json', report))
    predictions, raw_scores, failures, batches = [], [], [], []
    pending: dict[int, list[float]] = {}
    first_batch_time: dict[int, float] = {}
    profiler = SystemProfiler()
    profiler.start_session()
    started = time.perf_counter()
    processed_pairs = processed_images = 0
    total_images = sum((1 + len(queries[qi].reference_paths)) * len(row['ids'])
                       for qi, row in enumerate(rows))
    progress_rows = []
    for chunk, values, seconds in scored_batches(items, calibration['selected_batch'], score, failures):
        finished = time.perf_counter()
        batch_started = finished - seconds
        batches.append({'pairs': len(chunk), 'seconds': seconds})
        for (qi, ci), probability in zip(chunk, values):
            first_batch_time.setdefault(qi, batch_started)
            buffer = pending.setdefault(qi, [])
            if ci != len(buffer):
                raise ValueError('Mixed-query mapping order mismatch')
            buffer.append(float(probability))
            if len(buffer) == len(rows[qi]['ids']):
                row = rows[qi]
                s1 = np.asarray(row['scores'], dtype=np.float32)
                s1 = (s1 - s1.min()) / max(float(np.ptp(s1)), 1e-8)
                fused = (1 - cfg['fusion_alpha']) * s1 + cfg['fusion_alpha'] * np.asarray(buffer, dtype=np.float32)
                order = np.argsort(-fused, kind='stable')
                prediction = QueryPrediction(queries[qi].query_id, [row['ids'][i] for i in order])
                raw = {'query_id': prediction.query_id, 'ids': row['ids'], 'probs': buffer}
                predictions.append(prediction)
                raw_scores.append(raw)
                profiler.record_query((finished - first_batch_time.pop(qi)) * 1000, len(buffer))
                with (out / f'{name}.rerank_progress.jsonl').open('a', encoding='utf-8') as journal:
                    journal.write(json.dumps({**raw, 'prediction': asdict(prediction)}) + '\n')
                del pending[qi]
        processed_pairs += len(chunk)
        processed_images += sum(1 + len(queries[qi].reference_paths) for qi, _ in chunk)
        progress_rows.append(show_progress('rerank', processed_pairs, len(items), started, 'pairs',
            worker=name,
            queries=f'{len(predictions)}/{len(queries)}',
            image_occurrences=f'{processed_images}/{total_images}', batch_size=len(chunk), oom_batches=len(failures)))
    if pending or [p.query_id for p in predictions] != [q.query_id for q in queries]:
        raise ValueError('Incomplete mixed-query evaluation')
    wall = time.perf_counter() - started
    profiling = profiler.end_session()
    profiling.update(latency_semantics='query completion span in mixed-query batches, not serial online latency',
                     inference_wall_seconds=wall, throughput_pairs_per_second=len(items) / max(wall, 1e-9),
                     batches=batches, oom_batches=failures, calibration=calibration,
                     memory_progress_snapshots=progress_rows)
    return predictions, raw_scores, profiling


def worker(stage: str, name: str, out: Path) -> None:
    verify_source(out)
    cfg = yaml.safe_load((out / "suite.yaml").read_text(encoding="utf-8"))
    manifest = read(out / "selection.json")
    print(f'[dataset] Worker {stage}: loading CIRR val and verifying frozen inputs', flush=True)
    ds = load_data(Path(manifest["data_dir"]))
    selected = {q.query_id: q for q in ds.queries}
    queries = [selected[q] for q in manifest["query_ids"]]
    # Re-hash input images in each process so the frozen dataset is enforced.
    verify_dataset(ds, manifest["dataset_sha256"])
    if stage == "retrieve":
        from pipeline_lab.adapters import Encoder
        print(f'[retrieve] Loading {name}; model/checksum stage', flush=True)
        encoder = Encoder(name, cfg["models"][name], cfg["dtype"])
        audit = PipelineComplianceAuditor()
        s = cfg["models"][name]
        audit.register_component(name, s["id"], s["license"], s["parameters"], encoder.model, dtype=cfg["dtype"])
        if cfg.get('require_exact_public_models') and (
                audit.entries[-1].counted_mode != 'exact_pytorch'
                or audit.total_parameters != s['parameters']
                or getattr(getattr(encoder, 'bge', None), 'is_fallback', False)):
            raise RuntimeError('Public inference requires the exact real pretrained encoder; fallback forbidden')
        print(f'[preflight] START {name} image + composed query forward', flush=True)
        encoder.images([ds.corpus[0].image_path], 1)
        encoder.query(queries[0].reference_paths, queries[0].modification_text, cfg["text_weight"])
        sync()
        print(f'[preflight] PASS {name}; starting gallery encoding', flush=True)
        started = time.perf_counter()
        gallery = encoder.images([c.image_path for c in ds.corpus],
                                 cfg["models"][name].get("image_batch_size", cfg["image_batch_size"]))
        sync()
        offline = time.perf_counter() - started
        ids = [c.image_id for c in ds.corpus]
        # Warm up a selected query; exclude from online timings.
        encoder.query(queries[0].reference_paths, queries[0].modification_text, cfg["text_weight"])
        sync()
        profiler = SystemProfiler()
        profiler.start_session()
        rows = []
        query_started = time.perf_counter()
        for qi, q in enumerate(queries, 1):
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
            if qi % cfg.get('progress_interval_queries', 50) == 0 or qi == len(queries):
                show_progress('retrieve', qi, len(queries), query_started, 'queries')
        verify_source(out)
        save(out / f"{name}.retrieval.json", {"rows": rows, "audit": audit.to_dict(),
             "indexing_seconds": offline, "profiling": profiler.end_session()})
    else:
        from pipeline_lab.assets import resolve_snapshot
        from src.models.reranker import CrossModalReranker
        names = cfg["pipelines"][name]
        audit = PipelineComplianceAuditor()
        for model in names:
            for entry in read(out / f"{model}.retrieval.json")["audit"]["components"]:
                audit.add_audited_component(entry)
        spec = cfg["reranker"]
        print('[rerank] Loading Qwen reranker/checking weights', flush=True)
        model_path = resolve_snapshot(spec)
        reranker = CrossModalReranker(model_path, dtype=cfg["dtype"],
                    batch_size=spec["batch_size"], allow_fallback=False,
                    min_pixels=spec["min_pixels"], max_pixels=spec["max_pixels"])
        if reranker.using_fallback:
            raise RuntimeError("Fallback forbidden in pipeline lab")
        audit.register_component("reranker", spec["id"], spec["license"],
                                 spec["parameters"], reranker.torch_module, dtype=cfg["dtype"])
        source = [read(out / f"{model}.retrieval.json")["rows"] for model in names]
        for model_rows in source:
            if [r["query_id"] for r in model_rows] != manifest["query_ids"]:
                raise ValueError("Incomplete or reordered retrieval rows")
        rows = source[0] if len(source) == 1 else [
            rrf(list(items), cfg["rrf_constant"], cfg["pool_size"]) for items in zip(*source)]
        paths = {c.image_id: c.image_path for c in ds.corpus}
        q0 = queries[0]
        print('[warmup] START reranker forward', flush=True)
        reranker.score_candidates(q0.reference_paths, q0.modification_text, [paths[rows[0]["ids"][0]]])
        sync()
        print('[warmup] COMPLETE reranker forward', flush=True)
        if spec.get('batch_policy'):
            predictions, raw_scores, profiling = rerank_mixed(reranker, queries, rows, paths, cfg, out, name)
            qrels = {q.query_id: ds.qrels[q.query_id] for q in queries}
            verify_source(out)
            save(out / f'{name}.result.json', {
                'pipeline': name, 'query_ids': manifest['query_ids'],
                'selection_sha256': manifest['dataset_sha256'],
                'metrics': evaluate_predictions(predictions, qrels),
                'stage1_metrics': evaluate_predictions([QueryPrediction(r['query_id'], r['ids']) for r in rows], qrels),
                'audit': audit.to_dict(), 'rerank_profiling': profiling, 'rerank_scores': raw_scores,
                'predictions': [asdict(p) for p in predictions],
                'model_mode': {'fallback_mode': False, 'valid_for_submission': False,
                               'reason': 'CIRR val experiment with mixed-query throughput batching',
                               'evaluated_queries': len(queries),
                               'full_val': len(queries) == len(ds.queries)}})
            return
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
            # Preserve completed rows for diagnostics if a notebook is interrupted.
            # This journal is not a resume cache or a full-validation result.
            with (out / f"{name}.rerank_progress.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({**raw_scores[-1], "prediction": asdict(predictions[-1])}) + "\n")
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
    parser.add_argument("--runtime-dir", type=Path, help="Verified offline cirr-runtime component with BGE/reranker snapshots")
    parser.add_argument('--retrieve-only', action='store_true', help='Prepare a frozen retrieval cache for backend comparisons')
    parser.add_argument("--worker", choices=["retrieve", "rerank"], help=argparse.SUPPRESS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.name, args.output_dir)
        return
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.runtime_dir:
        if any(m != "bge" for p in args.pipelines for m in cfg["pipelines"][p]):
            parser.error("Offline cirr-runtime only supports the BGE pipeline")
        for spec, key in ((cfg["models"]["bge"], "bge"), (cfg["reranker"], "reranker")):
            spec.update(runtime_root=str(args.runtime_dir.resolve()), runtime_key=key)
    for name in args.pipelines:
        budget = audit_specs(cfg, cfg["pipelines"][name])
        print(name, budget.total_parameters, flush=True)
    if args.plan:
        return
    limit = 2 if args.smoke else (cfg["query_limit"] if args.queries is None else args.queries)
    if limit < 0:
        parser.error("--queries must be >= 0")
    print('[dataset] Loading CIRR val', flush=True)
    ds = load_data(args.data_dir)
    print(f'[dataset] Loaded images={len(ds.corpus)} queries={len(ds.queries)}', flush=True)
    for key, actual in (("expected_queries", len(ds.queries)), ("expected_images", len(ds.corpus))):
        if key in cfg and actual != cfg[key]:
            raise ValueError(f"Full-val protocol expected {key}={cfg[key]}, got {actual}")
    if cfg.get("require_full_val") and (args.smoke or limit != 0):
        parser.error("This frozen full-val config requires --queries 0 and forbids --smoke")
    queries = select_queries(ds.queries, cfg["seed"], limit)
    if not queries:
        raise ValueError("No validation queries")
    data_digest = dataset_hash(ds)
    if cfg.get('expected_dataset_sha256', data_digest) != data_digest:
        raise ValueError('CIRR content differs from the frozen baseline; do not compare as the same dataset')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "suite.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    save(out / "selection.json", {"data_dir": str(args.data_dir.resolve()), "split": "val",
         "query_ids": [q.query_id for q in queries], "corpus_count": len(ds.corpus),
         "dataset_sha256": data_digest, "smoke": args.smoke})
    provenance = {"hardware": SystemProfiler.get_hardware_info(), "packages": {}, "source_sha256": {}}
    for package in ("torch", "transformers", "numpy", "Pillow", "huggingface-hub"):
        provenance["packages"][package] = importlib.metadata.version(package)
    for package in ('qwen-vl-utils', 'av', 'requests'):
        try:
            provenance['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            provenance['packages'][package] = None
    provenance['thread_environment'] = {key: os.environ.get(key)
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    try:
        provenance["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        provenance["git_status"] = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        provenance["git_commit"] = None
        provenance["git_status"] = "Git metadata unavailable; use source hashes and component manifest"
    provenance["config_sha256"] = hashlib.sha256((out / "suite.yaml").read_bytes()).hexdigest()
    if (ROOT / "component_manifest.json").is_file():
        provenance["code_component_sha256"] = hashlib.sha256((ROOT / "component_manifest.json").read_bytes()).hexdigest()
    source_paths = [p for folder in (ROOT / 'pipeline_lab', ROOT / 'src') for p in folder.rglob('*.py')]
    source_paths.append(ROOT / 'scripts/teacher_batching.py')
    for relative in ('kaggle/shared/ensemble_runtime.py', 'kaggle/process_monitor.py',
                     'kaggle/offline_assets.py', 'kaggle/teacher_notebook_runtime.py',
                     'kaggle/retrieval_notebook_runtime.py'):
        if (ROOT / relative).is_file():
            source_paths.append(ROOT / relative)
    if (ROOT / 'scripts/benchmark_vllm_reranker.py').is_file():
        source_paths.append(ROOT / 'scripts/benchmark_vllm_reranker.py')
    for path in source_paths:
        provenance["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        target = out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    save(out / "provenance.json", provenance)
    status: dict[str, str] = {}
    models = list(dict.fromkeys(m for p in args.pipelines for m in cfg["pipelines"][p]))
    stages = [("retrieve", models)] if args.retrieve_only else [("retrieve", models), ("rerank", args.pipelines)]
    for stage, names in stages:
        for name in names:
            if stage == "rerank" and any(status.get("retrieve:" + m) != "ok" for m in cfg["pipelines"][name]):
                status[stage + ":" + name] = "blocked by retrieval failure"
                continue
            command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                       "--worker", stage, "--name", name, "--output-dir", str(out)]
            print(f"Running {stage}: {name} (log: {out / (name + '.' + stage + '.log')})", flush=True)
            returncode = run_streamed(command, out / f'{name}.{stage}.log', ROOT)
            status[stage + ":" + name] = "ok" if returncode == 0 else f"failed: exit {returncode}"
            save(out / "status.json", status)
    if args.retrieve_only:
        save(out / 'retrieval_only.json', {'complete': all(v == 'ok' for v in status.values()),
             'model_mode': {'valid_for_submission': False}, 'status': status})
        if not all(v == 'ok' for v in status.values()):
            raise SystemExit(1)
        print(f'[retrieve] Frozen cache ready: {out}', flush=True)
        return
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
