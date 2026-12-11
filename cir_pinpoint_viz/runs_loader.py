"""Read-only auto-discovery and parsing for all CIR & PinPoint runs, ZIPs, and traces."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import zipfile

from .data_loader import (
    REPO_ROOT,
    LoadedDataset,
    get_dataset,
    normalize_image_id,
    read_custom_registry,
)
from .metrics import (
    QueryEvalRecord,
    aggregate_metrics,
    compute_slice_breakdowns,
    evaluate_single_query,
)


@dataclass(slots=True)
class QueryTrace:
    query_id: str
    ranked_image_ids: list[str]
    stage1_ids: list[str] = field(default_factory=list)
    stage1_scores: dict[str, float] = field(default_factory=dict)
    rerank_probs: dict[str, float] = field(default_factory=dict)
    gate_reason: str | None = None
    reranked_count: int = 0
    latency_ms: float = 0.0
    max_ref_sims: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunDescriptor:
    run_id: str
    label: str
    dataset_id: str
    source_kind: str  # "pinpoint_std" | "result_json" | "replay_zip" | "outputs_dir" | "submission_csv" | "custom"
    source_path: Path
    inner_member: str = ""
    retrieval_member: str = ""
    group: str = "General"
    notes: str = ""
    has_stage1_trace: bool = False
    has_rerank_trace: bool = False


@dataclass(slots=True)
class LoadedRun:
    descriptor: RunDescriptor
    traces: dict[str, QueryTrace]
    diagnostics: dict[str, Any]
    reported_metrics: dict[str, Any]
    eval_records: dict[str, QueryEvalRecord]
    computed_metrics: dict[str, float]
    slices: dict[str, list[dict[str, Any]]]


def _make_run_id(prefix: str, text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}-{slug[:42]}-{digest}"


def _pretty_pinpoint_name(stem: str) -> str:
    mapping = {
        "bge_vl_clip_large_retrieval_results_licensed": "BGE-VL-CLIP-Large (MMRet-CLIP-L)",
        "bge_vl_mllm_s1_retrieval_results_licensed": "MMRet-MLLM-S1 (BGE-VL-MLLM-S1)",
        "bge_vl_mllm_s1_retrieval_results_licensed_reranked": "MMRet-MLLM-S1 + Reranked",
        "bge_vl_mllm_s2_retrieval_results_licensed": "MMRet-MLLM-S2",
        "gpt5_text_postmerge_standardized": "GPT-5-Text · Postmerge",
        "gpt5_text_premerge_standardized": "GPT-5-Text · Premerge",
        "gpt5_text_premerge_reranked_standardized": "GPT-5-Text · Premerge + Reranked",
        "metaclip2_retrieval_results_combined": "Meta CLIP 2 · Combined",
        "metaclip2_retrieval_results_image_only": "Meta CLIP 2 · Image Only",
        "metaclip2_retrieval_results_text_only": "Meta CLIP 2 · Text Only",
        "metaclip2_slerp_retrieval_results_licensed": "Meta CLIP 2 · SLERP",
    }
    return mapping.get(stem, stem.replace("_", " ").title())


def _infer_dataset_from_path_or_diag(path: Path, diag: dict[str, Any] | None = None) -> str:
    if diag:
        rc = diag.get("run_config", {})
        ds_type = str(rc.get("dataset_type", "")).lower()
        split = str(rc.get("split", "")).lower()
        if ds_type == "pinpoint":
            return "pinpoint"
        if ds_type == "cirr" and split in ("val", "test1", "train"):
            return f"cirr-{split}"
        if "demo" in str(rc.get("data_dir", "")).lower():
            return "demo"
    low = path.as_posix().lower()
    if "pinpoint" in low:
        return "pinpoint"
    if "demo" in low:
        return "demo"
    if "test1" in low:
        return "cirr-test1"
    if "train" in low:
        return "cirr-train"
    return "cirr-val"


def discover_runs() -> dict[str, RunDescriptor]:
    runs: dict[str, RunDescriptor] = {}

    # 1. Official PinPoint standardized baselines
    pp_std_dir = REPO_ROOT / "data" / "pinpoint-dataset" / "standardized_results"
    if pp_std_dir.is_dir():
        for fp in sorted(pp_std_dir.glob("*.json")):
            rid = _make_run_id("pp", fp.stem)
            runs[rid] = RunDescriptor(
                run_id=rid,
                label=_pretty_pinpoint_name(fp.stem),
                dataset_id="pinpoint",
                source_kind="pinpoint_std",
                source_path=fp,
                group="PinPoint Official Baselines",
                notes=f"Official PinPoint standardized result ({fp.name})",
            )

    # 2. Kaggle Result ZIPs
    kaggle_dir = REPO_ROOT / "kaggle_results"
    if kaggle_dir.is_dir():
        for zpath in sorted(kaggle_dir.glob("*.zip"), reverse=True):
            try:
                with zipfile.ZipFile(zpath) as zf:
                    names = zf.namelist()
            except (OSError, zipfile.BadZipFile):
                continue

            # 2a. *.result.json inside ZIP (e.g. bge_qwen_full_val)
            result_members = [n for n in names if n.endswith(".result.json")]
            retrieval_map = {
                n.removesuffix(".retrieval.json"): n
                for n in names
                if n.endswith(".retrieval.json")
            }
            for member in sorted(result_members):
                stem = member.removesuffix(".result.json")
                base_name = Path(stem).name
                ret_member = retrieval_map.get(stem, "")
                rid = _make_run_id("kzip", f"{zpath.stem}/{base_name}")
                runs[rid] = RunDescriptor(
                    run_id=rid,
                    label=f"{zpath.stem} · {base_name.upper()} + Qwen Rerank",
                    dataset_id="cirr-val",
                    source_kind="result_json",
                    source_path=zpath,
                    inner_member=member,
                    retrieval_member=ret_member,
                    group=f"Kaggle ZIP · {zpath.stem}",
                    notes=f"Extracted virtually from {zpath.name}:{member}",
                    has_stage1_trace=bool(ret_member),
                    has_rerank_trace=True,
                )
                if ret_member:
                    rid_s1 = _make_run_id("kzip-s1", f"{zpath.stem}/{base_name}")
                    runs[rid_s1] = RunDescriptor(
                        run_id=rid_s1,
                        label=f"{zpath.stem} · {base_name.upper()} Stage-1 Only",
                        dataset_id="cirr-val",
                        source_kind="retrieval_json",
                        source_path=zpath,
                        inner_member=ret_member,
                        group=f"Kaggle ZIP · {zpath.stem}",
                        notes=f"Stage-1 vector retrieval from {zpath.name}:{ret_member}",
                        has_stage1_trace=True,
                        has_rerank_trace=False,
                    )

            # 2b. results/replays/*.json (candidate_pools / ensemble_offline / bge_depth)
            replay_members = [
                n for n in names
                if "/replays/" in n and n.endswith(".json") and not n.endswith("_per_query.json")
            ]
            bge_ret = next((n for n in names if n.endswith("bge.retrieval.json")), "")
            for member in sorted(replay_members):
                arm_name = Path(member).stem
                rid = _make_run_id("kreplay", f"{zpath.stem}/{arm_name}")
                runs[rid] = RunDescriptor(
                    run_id=rid,
                    label=f"{zpath.stem} · {arm_name}",
                    dataset_id="cirr-val",
                    source_kind="replay_json",
                    source_path=zpath,
                    inner_member=member,
                    retrieval_member=bge_ret,
                    group=f"Kaggle Replay · {zpath.stem}",
                    notes=f"Replay arm {arm_name} from {zpath.name}",
                    has_stage1_trace=bool(bge_ret),
                    has_rerank_trace="alpha0." in arm_name or "alpha1" in arm_name,
                )

    # 3. Local outputs/ directories
    outputs_dir = REPO_ROOT / "outputs"
    if outputs_dir.is_dir():
        # 3a. *.result.json in outputs (e.g. pipeline_lab)
        for fp in sorted(outputs_dir.rglob("*.result.json")):
            stem = fp.name.removesuffix(".result.json")
            ret_fp = fp.with_name(f"{stem}.retrieval.json")
            rid = _make_run_id("lab", str(fp.relative_to(outputs_dir)))
            rel_parent = fp.parent.relative_to(outputs_dir).as_posix()
            runs[rid] = RunDescriptor(
                run_id=rid,
                label=f"{rel_parent} · {stem}",
                dataset_id="cirr-val",
                source_kind="result_json",
                source_path=fp,
                retrieval_member=str(ret_fp) if ret_fp.is_file() else "",
                group=f"Local Lab · {rel_parent}",
                notes=f"Local pipeline lab result ({fp.relative_to(REPO_ROOT)})",
                has_stage1_trace=ret_fp.is_file(),
                has_rerank_trace=True,
            )

        # 3b. Standard run_retrieval.py outputs (results.jsonl or results.json)
        seen_dirs: set[Path] = set()
        for pattern in ("results.jsonl", "results.json"):
            for fp in sorted(outputs_dir.rglob(pattern)):
                run_dir = fp.parent
                if run_dir in seen_dirs:
                    continue
                seen_dirs.add(run_dir)
                diag_fp = run_dir / "pipeline_diagnostics.json"
                diag = None
                if diag_fp.is_file():
                    try:
                        diag = json.loads(diag_fp.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        diag = None
                ds_id = _infer_dataset_from_path_or_diag(run_dir, diag)
                rel_name = run_dir.relative_to(outputs_dir).as_posix()
                has_work = (run_dir / "work" / "stage1.jsonl").is_file()
                rid = _make_run_id("out", rel_name)
                runs[rid] = RunDescriptor(
                    run_id=rid,
                    label=f"Local · {rel_name}",
                    dataset_id=ds_id,
                    source_kind="outputs_dir",
                    source_path=run_dir,
                    group="Local Outputs",
                    notes=f"Run directory outputs/{rel_name}",
                    has_stage1_trace=has_work,
                    has_rerank_trace=has_work or (diag is not None and bool(diag.get("rerank_gate_reasons"))),
                )

    # 4. Custom registered runs inside cir_pinpoint_viz/custom_registry.json
    for entry in read_custom_registry().get("runs", []):
        rid = str(entry.get("id", "")).strip()
        p = Path(entry.get("path", ""))
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if rid and p.exists():
            runs[rid] = RunDescriptor(
                run_id=rid,
                label=str(entry.get("label") or rid),
                dataset_id=str(entry.get("dataset_id") or "cirr-val"),
                source_kind=str(entry.get("source_kind") or "auto"),
                source_path=p,
                inner_member=str(entry.get("inner_member") or ""),
                group="Custom / Uploaded Runs",
                notes=str(entry.get("notes") or f"Custom file {p.name}"),
            )

    return runs


def _read_json_from_source(path: Path, inner_member: str = "") -> Any:
    if inner_member and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read(inner_member).decode("utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_predictions_any(
    desc: RunDescriptor, ds: LoadedDataset
) -> tuple[dict[str, QueryTrace], dict[str, Any], dict[str, Any]]:
    traces: dict[str, QueryTrace] = {}
    diagnostics: dict[str, Any] = {}
    reported_metrics: dict[str, Any] = {}

    if desc.source_kind == "pinpoint_std" or (
        desc.source_kind == "auto" and desc.source_path.suffix.lower() == ".json"
    ):
        raw = _read_json_from_source(desc.source_path, desc.inner_member)
        if isinstance(raw, dict) and "predictions" not in raw and "results" not in raw:
            # Standardized PinPoint dict: {"00001": {"retrieved_items": [...]}} or {"00001": [...]}
            for raw_qid, val in raw.items():
                qid = ds.resolve_query_id(raw_qid)
                if qid is None:
                    continue
                items = val.get("retrieved_items", []) if isinstance(val, dict) else list(val)
                ranked = [normalize_image_id(str(x)) for x in items]
                traces[qid] = QueryTrace(query_id=qid, ranked_image_ids=ranked)
            return traces, diagnostics, reported_metrics

    if desc.source_kind == "result_json":
        raw = _read_json_from_source(desc.source_path, desc.inner_member)
        reported_metrics = dict(raw.get("metrics") or {})
        diagnostics = {
            "pipeline": raw.get("pipeline"),
            "audit": raw.get("audit"),
            "model_mode": raw.get("model_mode"),
            "rerank_profiling": raw.get("rerank_profiling"),
            "stage1_metrics": raw.get("stage1_metrics"),
        }
        if desc.source_path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(desc.source_path) as zf:
                    prov = next((n for n in zf.namelist() if n.endswith("provenance.json")), None)
                    cal = next((n for n in zf.namelist() if n.endswith("batch_calibration.json")), None)
                    if prov:
                        diagnostics["provenance"] = json.loads(zf.read(prov).decode("utf-8"))
                    if cal:
                        diagnostics["batch_calibration"] = json.loads(zf.read(cal).decode("utf-8"))
            except (OSError, ValueError):
                pass

        rerank_map: dict[str, dict[str, float]] = {}
        for rrow in raw.get("rerank_scores") or []:
            rqid = ds.resolve_query_id(rrow.get("query_id", ""))
            if rqid:
                rerank_map[rqid] = {
                    normalize_image_id(str(cid)): float(p)
                    for cid, p in zip(rrow.get("ids", []), rrow.get("probs", []))
                }

        s1_map: dict[str, tuple[list[str], dict[str, float]]] = {}
        if desc.retrieval_member:
            try:
                ret_raw = (
                    _read_json_from_source(desc.source_path, desc.retrieval_member)
                    if desc.source_path.suffix.lower() == ".zip"
                    else json.loads(Path(desc.retrieval_member).read_text(encoding="utf-8"))
                )
                diagnostics["indexing_seconds"] = ret_raw.get("indexing_seconds")
                diagnostics["stage1_profiling"] = ret_raw.get("profiling")
                for row in ret_raw.get("rows") or []:
                    rqid = ds.resolve_query_id(row.get("query_id", ""))
                    if rqid:
                        ids = [normalize_image_id(str(x)) for x in row.get("ids", [])]
                        scores = {cid: float(sc) for cid, sc in zip(ids, row.get("scores", []))}
                        s1_map[rqid] = (ids, scores)
            except (OSError, ValueError, KeyError):
                pass

        for pred in raw.get("predictions") or []:
            qid = ds.resolve_query_id(pred.get("query_id", ""))
            if not qid:
                continue
            ranked = [normalize_image_id(str(x)) for x in pred.get("ranked_image_ids", [])]
            s1_ids, s1_scores = s1_map.get(qid, ([], {}))
            rr_probs = rerank_map.get(qid, {})
            traces[qid] = QueryTrace(
                query_id=qid,
                ranked_image_ids=ranked,
                stage1_ids=s1_ids,
                stage1_scores=s1_scores,
                rerank_probs=rr_probs,
                gate_reason=pred.get("gate_reason"),
                reranked_count=int(pred.get("reranked_count") or len(rr_probs)),
                latency_ms=float(pred.get("latency_ms") or 0.0),
            )
        return traces, diagnostics, reported_metrics

    if desc.source_kind == "retrieval_json":
        raw = _read_json_from_source(desc.source_path, desc.inner_member)
        diagnostics = {
            "audit": raw.get("audit"),
            "indexing_seconds": raw.get("indexing_seconds"),
            "stage1_profiling": raw.get("profiling"),
        }
        for row in raw.get("rows") or []:
            qid = ds.resolve_query_id(row.get("query_id", ""))
            if not qid:
                continue
            ids = [normalize_image_id(str(x)) for x in row.get("ids", [])]
            scores = {cid: float(sc) for cid, sc in zip(ids, row.get("scores", []))}
            traces[qid] = QueryTrace(
                query_id=qid,
                ranked_image_ids=ids,
                stage1_ids=ids,
                stage1_scores=scores,
            )
        return traces, diagnostics, reported_metrics

    if desc.source_kind == "replay_json":
        raw = _read_json_from_source(desc.source_path, desc.inner_member)
        reported_metrics = dict(raw.get("metrics") or {})
        diagnostics = {
            "arm": raw.get("arm"),
            "alpha": raw.get("alpha"),
            "candidate_pool_pairs": raw.get("candidate_pool_pairs"),
            "candidates_min_mean_max": raw.get("candidates_min_mean_max"),
            "recall_at_entire_pool": raw.get("recall_at_entire_pool"),
            "model_mode": raw.get("model_mode"),
            "audit": raw.get("audit"),
        }
        s1_map = {}
        if desc.retrieval_member:
            try:
                ret_raw = _read_json_from_source(desc.source_path, desc.retrieval_member)
                for row in ret_raw.get("rows") or []:
                    rqid = ds.resolve_query_id(row.get("query_id", ""))
                    if rqid:
                        ids = [normalize_image_id(str(x)) for x in row.get("ids", [])]
                        scores = {cid: float(sc) for cid, sc in zip(ids, row.get("scores", []))}
                        s1_map[rqid] = (ids, scores)
            except (OSError, ValueError, KeyError):
                pass
        for pred in raw.get("predictions") or []:
            qid = ds.resolve_query_id(pred.get("query_id", ""))
            if not qid:
                continue
            ranked = [normalize_image_id(str(x)) for x in pred.get("ranked_image_ids", [])]
            s1_ids, s1_scores = s1_map.get(qid, ([], {}))
            traces[qid] = QueryTrace(
                query_id=qid,
                ranked_image_ids=ranked,
                stage1_ids=s1_ids,
                stage1_scores=s1_scores,
            )
        return traces, diagnostics, reported_metrics

    if desc.source_kind == "outputs_dir":
        diag_fp = desc.source_path / "pipeline_diagnostics.json"
        if diag_fp.is_file():
            diagnostics = json.loads(diag_fp.read_text(encoding="utf-8"))
            reported_metrics = dict(diagnostics.get("evaluation_metrics") or {})

        # Optional stage1 + rerank trace
        s1_traces: dict[str, dict[str, Any]] = {}
        s1_fp = desc.source_path / "work" / "stage1.jsonl"
        if s1_fp.is_file():
            for line in s1_fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rqid = ds.resolve_query_id(rec.get("query_id", ""))
                if rqid:
                    s1_traces[rqid] = rec

        rr_traces: dict[str, dict[str, float]] = {}
        work_dir = desc.source_path / "work"
        if work_dir.is_dir():
            for rr_fp in sorted(work_dir.glob("rerank_scores*.jsonl")):
                for line in rr_fp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rqid = ds.resolve_query_id(rec.get("query_id", ""))
                    if rqid:
                        bucket = rr_traces.setdefault(rqid, {})
                        for k, v in (rec.get("scores") or {}).items():
                            bucket[normalize_image_id(str(k))] = float(v)

        jsonl_fp = desc.source_path / "results.jsonl"
        json_fp = desc.source_path / "results.json"
        rows: list[dict[str, Any]] = []
        if jsonl_fp.is_file():
            rows = [json.loads(ln) for ln in jsonl_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        elif json_fp.is_file():
            data = json.loads(json_fp.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("predictions", [])

        for row in rows:
            qid = ds.resolve_query_id(row.get("query_id", ""))
            if not qid:
                continue
            raw_ids = row.get("ranked_image_ids") or row.get("candidate_ids") or []
            ranked = [normalize_image_id(str(x)) for x in raw_ids]
            s1_rec = s1_traces.get(qid, {})
            s1_ids = [normalize_image_id(str(x)) for x in s1_rec.get("candidate_ids", [])]
            s1_scores = {
                cid: float(sc)
                for cid, sc in zip(s1_ids, s1_rec.get("stage1_scores", []))
            }
            max_ref_sims = {
                cid: float(sc)
                for cid, sc in zip(s1_ids, s1_rec.get("max_ref_sims", []))
            }
            rr_probs = rr_traces.get(qid, {})
            if not rr_probs and row.get("candidates"):
                for cand in row["candidates"]:
                    cid = normalize_image_id(str(cand.get("image_id", "")))
                    if cand.get("rerank_prob") is not None:
                        rr_probs[cid] = float(cand["rerank_prob"])
                    if cand.get("stage1_score") is not None and cid not in s1_scores:
                        s1_scores[cid] = float(cand["stage1_score"])
            traces[qid] = QueryTrace(
                query_id=qid,
                ranked_image_ids=ranked,
                stage1_ids=s1_ids,
                stage1_scores=s1_scores,
                rerank_probs=rr_probs,
                gate_reason=row.get("gate_reason"),
                reranked_count=int(row.get("reranked_count") or len(rr_probs)),
                latency_ms=float(row.get("latency_ms") or 0.0),
                max_ref_sims=max_ref_sims,
            )
        return traces, diagnostics, reported_metrics

    # Submission CSV or custom JSON/JSONL
    if desc.source_path.suffix.lower() == ".csv":
        with desc.source_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_qid = row.get("input_id") or row.get("query_id") or ""
                qid = ds.resolve_query_id(raw_qid)
                if not qid:
                    continue
                raw_arr = row.get("image_ids") or "[]"
                ids = json.loads(raw_arr) if isinstance(raw_arr, str) else list(raw_arr)
                traces[qid] = QueryTrace(
                    query_id=qid,
                    ranked_image_ids=[normalize_image_id(str(x)) for x in ids],
                )
        return traces, diagnostics, reported_metrics

    if desc.source_path.suffix.lower() == ".jsonl":
        for line in desc.source_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = ds.resolve_query_id(row.get("query_id", ""))
            if not qid:
                continue
            raw_ids = row.get("ranked_image_ids") or row.get("candidate_ids") or []
            traces[qid] = QueryTrace(
                query_id=qid,
                ranked_image_ids=[normalize_image_id(str(x)) for x in raw_ids],
            )
        return traces, diagnostics, reported_metrics

    raw = json.loads(desc.source_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        for row in raw:
            qid = ds.resolve_query_id(row.get("query_id", ""))
            if qid:
                raw_ids = row.get("ranked_image_ids") or row.get("candidate_ids") or []
                traces[qid] = QueryTrace(
                    query_id=qid,
                    ranked_image_ids=[normalize_image_id(str(x)) for x in raw_ids],
                )
    return traces, diagnostics, reported_metrics


@lru_cache(maxsize=12)
def get_run(run_id: str) -> LoadedRun:
    runs = discover_runs()
    if run_id not in runs:
        raise KeyError(f"Unknown run_id '{run_id}'.")
    desc = runs[run_id]
    ds = get_dataset(desc.dataset_id)
    traces, diagnostics, reported_metrics = _parse_predictions_any(desc, ds)

    eval_records: dict[str, QueryEvalRecord] = {}
    base_query_map: dict[str, str] = {}
    ranked_map: dict[str, list[str]] = {}
    positives_map: dict[str, set[str]] = {}
    queries_meta: dict[str, dict[str, Any]] = {}

    for qid, trace in traces.items():
        q = ds.query_by_id.get(qid)
        if q is None:
            continue
        queries_meta[qid] = q.to_meta_dict()
        if q.positive_ids:
            rec = evaluate_single_query(
                query_id=qid,
                ranked_ids=trace.ranked_image_ids,
                positives=q.positive_ids,
                hard_negatives=q.hard_negative_ids,
                stage1_ids=trace.stage1_ids or None,
            )
            eval_records[qid] = rec
            base_query_map[qid] = q.base_query_id
            ranked_map[qid] = trace.ranked_image_ids
            positives_map[qid] = q.positive_ids

    computed = aggregate_metrics(
        eval_records.values(),
        base_query_map=base_query_map,
        ranked_map=ranked_map,
        positives_map=positives_map,
    )
    slices = compute_slice_breakdowns(eval_records, queries_meta)

    return LoadedRun(
        descriptor=desc,
        traces=traces,
        diagnostics=diagnostics,
        reported_metrics=reported_metrics,
        eval_records=eval_records,
        computed_metrics=computed,
        slices=slices,
    )


def clear_runs_cache() -> None:
    get_run.cache_clear()
