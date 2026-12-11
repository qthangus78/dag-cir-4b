"""FastAPI backend for the standalone CIR & PinPoint Visual Analytics Studio."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .data_loader import (
    REPO_ROOT,
    VIZ_ROOT,
    clear_dataset_cache,
    discover_datasets,
    get_dataset,
    read_custom_registry,
    write_custom_registry,
)
from .metrics import compare_two_runs, evaluate_single_query
from .runs_loader import clear_runs_cache, discover_runs, get_run


STATIC_DIR = VIZ_ROOT / "static"
UPLOADS_DIR = VIZ_ROOT / "uploads"

app = FastAPI(
    title="CIR & PinPoint Visual Analytics Studio",
    version="0.1.0",
    description="Standalone read-only web workbench for CIRR, PinPoint, and multi-run retrieval diagnostics.",
)


class RegisterDatasetRequest(BaseModel):
    id: str
    label: str
    root_dir: str
    kind: str = "unified"
    split: str = "val"
    description: str = ""
    eval_only: bool = False


class RegisterRunRequest(BaseModel):
    id: str
    label: str
    dataset_id: str
    path: str
    source_kind: str = "auto"
    notes: str = ""


def _image_url(dataset_id: str, image_id: str) -> str:
    return f"/api/image/{quote(dataset_id, safe='')}/{quote(image_id, safe='')}"


def _placeholder_svg(image_id: str) -> bytes:
    safe_id = image_id.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" viewBox="0 0 320 240">'
        f'<rect width="320" height="240" fill="#161b26"/>'
        f'<rect x="12" y="12" width="296" height="216" rx="10" fill="none" stroke="#2d3748" stroke-dasharray="6 4"/>'
        f'<text x="160" y="110" text-anchor="middle" fill="#94a3b8" font-family="sans-serif" font-size="13">Image unavailable locally</text>'
        f'<text x="160" y="135" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="11">{safe_id[:28]}</text>'
        f"</svg>"
    )
    return svg.encode("utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "read_only": True, "viz_root": str(VIZ_ROOT)}


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    specs = discover_datasets()
    items = []
    for did, info in specs.items():
        items.append({
            "dataset_id": info.dataset_id,
            "label": info.label,
            "kind": info.kind,
            "split": info.split,
            "description": info.description,
            "eval_only": info.eval_only,
            "root_dir": str(info.root_dir),
        })
    return {"datasets": items}


@app.get("/api/datasets/{dataset_id}/overview")
def dataset_overview(dataset_id: str) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    multi_cnt = sum(1 for q in ds.queries if q.is_multi_image)
    q_cnt = sum(1 for q in ds.queries if q.is_question)
    neg_cnt = sum(1 for q in ds.queries if q.has_negation)
    labeled_cnt = sum(1 for q in ds.queries if q.positive_ids)
    avg_pos = round(sum(len(q.positive_ids) for q in ds.queries) / max(1, labeled_cnt), 2) if labeled_cnt else 0.0
    avg_neg = round(sum(len(q.hard_negative_ids) for q in ds.queries) / max(1, labeled_cnt), 2) if labeled_cnt else 0.0
    multi_clusters = sum(1 for members in ds.paraphrase_clusters.values() if len(members) > 1)

    return {
        "dataset_id": ds.dataset_id,
        "label": ds.label,
        "kind": ds.kind,
        "split": ds.split,
        "description": ds.description,
        "eval_only": ds.eval_only,
        "stats": {
            "num_corpus_images": len(ds.corpus_ids),
            "num_queries": len(ds.queries),
            "num_labeled_queries": labeled_cnt,
            "num_multi_image_queries": multi_cnt,
            "pct_multi_image": round(100.0 * multi_cnt / max(1, len(ds.queries)), 2),
            "num_question_queries": q_cnt,
            "pct_question": round(100.0 * q_cnt / max(1, len(ds.queries)), 2),
            "num_negation_queries": neg_cnt,
            "pct_negation": round(100.0 * neg_cnt / max(1, len(ds.queries)), 2),
            "avg_positives": avg_pos,
            "avg_hard_negatives": avg_neg,
            "paraphrase_clusters": multi_clusters,
        },
        "facets": ds.facets,
    }


@app.get("/api/datasets/{dataset_id}/queries")
def list_queries(
    dataset_id: str,
    q: str = "",
    category: str = "",
    l1_interest: str = "",
    skin_tone: str = "",
    modality: str = "",
    syntax: str = "",
    length: str = "",
    negation: str = "",
    run_id: str = "",
    outcome: str = "all",
    sort: str = "default",
    offset: int = Query(0, ge=0),
    limit: int = Query(40, ge=1, le=200),
) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    run = None
    if run_id:
        try:
            run = get_run(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    needle = q.strip().lower()
    matched: list[dict[str, Any]] = []

    for item in ds.queries:
        if needle:
            hay = f"{item.query_id} {item.modification_text} {' '.join(item.reference_ids)} {item.query_category} {item.l1_interest}".lower()
            if needle not in hay:
                continue
        if category and item.query_category != category:
            continue
        if l1_interest and item.l1_interest != l1_interest:
            continue
        if skin_tone and item.skin_tone_bucket != skin_tone:
            continue
        if modality and item.modality_mode != modality:
            continue
        if syntax and item.syntax_style != syntax:
            continue
        if length and item.length_category != length:
            continue
        if negation == "Yes" and not item.has_negation:
            continue
        if negation == "No" and item.has_negation:
            continue

        ev = run.eval_records.get(item.query_id) if run else None
        trace = run.traces.get(item.query_id) if run else None
        if run and outcome != "all":
            if trace is None:
                continue
            if ev is None and outcome in (
                "miss_top1", "miss_top10", "miss_top50", "hit_top1",
                "neg_contaminated", "stage2_improved", "stage2_regressed",
            ):
                continue
            if outcome == "miss_top1" and ev.hit1 > 0:
                continue
            if outcome == "miss_top10" and ev.hit10 > 0:
                continue
            if outcome == "miss_top50" and ev.hit50 > 0:
                continue
            if outcome == "hit_top1" and ev.hit1 <= 0:
                continue
            if outcome == "neg_contaminated" and ev.neg10_count == 0:
                continue
            if outcome == "stage2_improved" and (ev.rank_gain is None or ev.rank_gain <= 0):
                continue
            if outcome == "stage2_regressed" and (ev.rank_gain is None or ev.rank_gain >= 0):
                continue

        matched.append({
            "query_id": item.query_id,
            "instruction": item.modification_text,
            "reference_ids": item.reference_ids,
            "reference_urls": [_image_url(dataset_id, r) for r in item.reference_ids],
            "query_category": item.query_category,
            "l1_interest": item.l1_interest,
            "skin_tone_bucket": item.skin_tone_bucket,
            "is_multi_image": item.is_multi_image,
            "is_question": item.is_question,
            "has_negation": item.has_negation,
            "length_category": item.length_category,
            "n_pos": len(item.positive_ids),
            "n_neg": len(item.hard_negative_ids),
            "eval": ev.to_dict() if ev else None,
            "has_trace": trace is not None,
        })

    if sort == "worst_ap10":
        matched.sort(key=lambda x: (x["eval"]["ap10"] if x["eval"] else 999.0, -(x["eval"]["neg10_count"] if x["eval"] else 0)))
    elif sort == "best_ap10":
        matched.sort(key=lambda x: (-(x["eval"]["ap10"] if x["eval"] else -1.0)))
    elif sort == "highest_neg10":
        matched.sort(key=lambda x: (-(x["eval"]["neg10_count"] if x["eval"] else -1), x["eval"]["ap10"] if x["eval"] else 999.0))
    elif sort == "biggest_gain":
        matched.sort(key=lambda x: (-(x["eval"]["rank_gain"] if (x["eval"] and x["eval"]["rank_gain"] is not None) else -9999)))
    elif sort == "biggest_loss":
        matched.sort(key=lambda x: ((x["eval"]["rank_gain"] if (x["eval"] and x["eval"]["rank_gain"] is not None) else 9999)))
    elif sort == "most_positives":
        matched.sort(key=lambda x: -x["n_pos"])

    total = len(matched)
    page = matched[offset : offset + limit]
    return {"total": total, "offset": offset, "limit": limit, "items": page}


def _annotate_ranked_items(
    dataset_id: str,
    ds: LoadedDataset,
    query: Any,
    trace: Any,
    max_items: int = 50,
) -> list[dict[str, Any]]:
    stage1_rank_of = {cid: idx for idx, cid in enumerate(trace.stage1_ids, start=1)}
    ref_set = set(query.reference_ids)
    items = []
    for rank_idx, cid in enumerate(trace.ranked_image_ids[:max_items], start=1):
        if cid in query.positive_ids:
            label = "positive"
        elif cid in query.hard_negative_ids:
            label = "hard_negative"
        elif cid in query.soft_positives:
            label = "soft_positive"
        elif cid in ref_set:
            label = "reference"
        else:
            label = "neutral"

        s1_rank = stage1_rank_of.get(cid)
        items.append({
            "rank": rank_idx,
            "image_id": cid,
            "image_url": _image_url(dataset_id, cid),
            "cdn_url": ds.image_urls.get(cid, ""),
            "label": label,
            "soft_score": query.soft_positives.get(cid),
            "stage1_rank": s1_rank,
            "rank_delta": (s1_rank - rank_idx) if s1_rank is not None else None,
            "stage1_score": round(trace.stage1_scores[cid], 5) if cid in trace.stage1_scores else None,
            "rerank_prob": round(trace.rerank_probs[cid], 5) if cid in trace.rerank_probs else None,
            "max_ref_sim": round(trace.max_ref_sims[cid], 5) if cid in trace.max_ref_sims else None,
        })
    return items


@app.get("/api/datasets/{dataset_id}/queries/{query_id}")
def get_query_detail(dataset_id: str, query_id: str, run_id: str = "") -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    resolved_qid = ds.resolve_query_id(query_id)
    if not resolved_qid:
        raise HTTPException(404, f"Query '{query_id}' not found in dataset '{dataset_id}'.")
    vq = ds.query_by_id[resolved_qid]

    siblings = []
    for sib_id in ds.paraphrase_clusters.get(vq.base_query_id, []):
        sib = ds.query_by_id[sib_id]
        siblings.append({
            "query_id": sib.query_id,
            "instruction": sib.modification_text,
            "syntax_style": sib.syntax_style,
            "length_category": sib.length_category,
            "is_current": sib.query_id == vq.query_id,
        })

    run_payload = None
    if run_id:
        try:
            run = get_run(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        trace = run.traces.get(vq.query_id)
        ev = run.eval_records.get(vq.query_id)
        if trace:
            annotated = _annotate_ranked_items(dataset_id, ds, vq, trace, max_items=50)
            # Also list Stage-1 pool items that were NOT reranked or dropped from top-50
            top50_set = {x["image_id"] for x in annotated}
            dropped_pos = [
                {
                    "image_id": cid,
                    "image_url": _image_url(dataset_id, cid),
                    "stage1_rank": trace.stage1_ids.index(cid) + 1 if cid in trace.stage1_ids else None,
                }
                for cid in sorted(vq.positive_ids)
                if cid not in top50_set
            ]
            run_payload = {
                "run_id": run_id,
                "label": run.descriptor.label,
                "gate_reason": trace.gate_reason,
                "reranked_count": trace.reranked_count,
                "latency_ms": trace.latency_ms,
                "eval": ev.to_dict() if ev else None,
                "ranked_items": annotated,
                "missed_positives": dropped_pos[:24],
                "can_simulate_fusion": (not ds.eval_only) and bool(trace.stage1_scores) and bool(trace.rerank_probs),
            }

    return {
        "dataset_id": dataset_id,
        "eval_only": ds.eval_only,
        "query": {
            **vq.to_meta_dict(),
            "reference_images": [
                {"image_id": rid, "image_url": _image_url(dataset_id, rid), "cdn_url": ds.image_urls.get(rid, "")}
                for rid in vq.reference_ids
            ],
            "positives": [
                {"image_id": pid, "image_url": _image_url(dataset_id, pid), "cdn_url": ds.image_urls.get(pid, "")}
                for pid in sorted(vq.positive_ids)[:36]
            ],
            "hard_negatives": [
                {"image_id": nid, "image_url": _image_url(dataset_id, nid), "cdn_url": ds.image_urls.get(nid, "")}
                for nid in sorted(vq.hard_negative_ids)[:36]
            ],
            "soft_positives": [
                {"image_id": sid, "score": sc, "image_url": _image_url(dataset_id, sid)}
                for sid, sc in sorted(vq.soft_positives.items(), key=lambda kv: -kv[1])
            ],
            "group_members": [
                {"image_id": mid, "image_url": _image_url(dataset_id, mid)}
                for mid in vq.group_members
            ],
            "paraphrase_siblings": siblings,
        },
        "run_trace": run_payload,
    }


@app.get("/api/datasets/{dataset_id}/paraphrases")
def list_paraphrase_clusters(
    dataset_id: str,
    run_id: str = "",
    q: str = "",
    category: str = "",
    sort: str = "worst_spread",
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    run = get_run(run_id) if run_id else None
    needle = q.strip().lower()
    clusters: list[dict[str, Any]] = []

    for base_id, qids in ds.paraphrase_clusters.items():
        if len(qids) < 2:
            continue
        first_q = ds.query_by_id[qids[0]]
        if category and first_q.query_category != category:
            continue
        if needle:
            joined = " ".join(ds.query_by_id[qid].modification_text for qid in qids).lower()
            if needle not in joined and needle not in base_id.lower():
                continue

        variants = []
        ap10s = []
        for qid in qids:
            vq = ds.query_by_id[qid]
            ev = run.eval_records.get(qid) if run else None
            if ev is not None:
                ap10s.append(ev.ap10)
            variants.append({
                "query_id": qid,
                "instruction": vq.modification_text,
                "syntax_style": vq.syntax_style,
                "length_category": vq.length_category,
                "has_negation": vq.has_negation,
                "ap10": round(ev.ap10, 5) if ev else None,
                "first_pos_rank": ev.first_pos_rank if ev else None,
                "neg10_count": ev.neg10_count if ev else None,
            })

        spread = round(max(ap10s) - min(ap10s), 5) if len(ap10s) > 1 else None
        mean_ap10 = round(sum(ap10s) / len(ap10s), 5) if ap10s else None
        clusters.append({
            "base_query_id": base_id,
            "query_category": first_q.query_category,
            "l1_interest": first_q.l1_interest,
            "is_multi_image": first_q.is_multi_image,
            "reference_images": [
                {"image_id": rid, "image_url": _image_url(dataset_id, rid)}
                for rid in first_q.reference_ids
            ],
            "n_variants": len(variants),
            "ap10_spread": spread,
            "mean_ap10": mean_ap10,
            "variants": variants,
        })

    if sort == "worst_spread":
        clusters.sort(key=lambda c: (-(c["ap10_spread"] if c["ap10_spread"] is not None else -1.0)))
    elif sort == "lowest_mean":
        clusters.sort(key=lambda c: (c["mean_ap10"] if c["mean_ap10"] is not None else 999.0))
    elif sort == "most_variants":
        clusters.sort(key=lambda c: -c["n_variants"])

    return {
        "total": len(clusters),
        "offset": offset,
        "limit": limit,
        "items": clusters[offset : offset + limit],
    }


@app.get("/api/datasets/{dataset_id}/corpus")
def browse_corpus(
    dataset_id: str,
    q: str = "",
    offset: int = Query(0, ge=0),
    limit: int = Query(48, ge=1, le=200),
) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    needle = q.strip().lower()
    if needle:
        matched = [cid for cid in ds.corpus_ids if needle in cid.lower()]
    else:
        matched = ds.corpus_ids
    total = len(matched)
    page = [
        {
            "image_id": cid,
            "image_url": _image_url(dataset_id, cid),
            "cdn_url": ds.image_urls.get(cid, ""),
            "local_exists": ds.image_paths[cid].is_file() if cid in ds.image_paths else False,
        }
        for cid in matched[offset : offset + limit]
    ]
    return {"total": total, "offset": offset, "limit": limit, "items": page}


@app.get("/api/runs")
def list_runs(dataset_id: str = "") -> dict[str, Any]:
    all_runs = discover_runs()
    items = []
    for rid, desc in all_runs.items():
        if dataset_id and desc.dataset_id != dataset_id:
            continue
        items.append({
            "run_id": desc.run_id,
            "label": desc.label,
            "dataset_id": desc.dataset_id,
            "source_kind": desc.source_kind,
            "group": desc.group,
            "notes": desc.notes,
            "has_stage1_trace": desc.has_stage1_trace,
            "has_rerank_trace": desc.has_rerank_trace,
        })
    return {"runs": items}


@app.get("/api/runs/{run_id}/summary")
def run_summary(run_id: str) -> dict[str, Any]:
    try:
        run = get_run(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    gate_counts = Counter(t.gate_reason for t in run.traces.values() if t.gate_reason)
    ds = get_dataset(run.descriptor.dataset_id)

    return {
        "run_id": run.descriptor.run_id,
        "label": run.descriptor.label,
        "dataset_id": run.descriptor.dataset_id,
        "eval_only": ds.eval_only,
        "group": run.descriptor.group,
        "notes": run.descriptor.notes,
        "num_predictions": len(run.traces),
        "num_evaluated": len(run.eval_records),
        "computed_metrics": run.computed_metrics,
        "reported_metrics": run.reported_metrics,
        "slices": run.slices,
        "gate_reasons": dict(gate_counts),
        "diagnostics": run.diagnostics,
    }


@app.get("/api/runs/{run_id}/simulate")
def simulate_fusion(
    run_id: str,
    query_id: str,
    alpha: float = Query(0.68, ge=0.0, le=1.0),
    clone_penalty: float = Query(0.0, ge=0.0, le=1.0),
    clone_threshold: float = Query(0.965, ge=0.5, le=1.0),
    tail_prior: float = Query(0.0, ge=0.0, le=1.0),
    top_k: int = Query(50, ge=1, le=50),
) -> dict[str, Any]:
    try:
        run = get_run(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    ds = get_dataset(run.descriptor.dataset_id)
    if ds.eval_only:
        raise HTTPException(
            403,
            "DR-02 Compliance Block: interactive fusion simulation is disabled on PinPoint (evaluation-only).",
        )

    resolved_qid = ds.resolve_query_id(query_id)
    if not resolved_qid or resolved_qid not in run.traces:
        raise HTTPException(404, f"Trace for query '{query_id}' not found.")

    trace = run.traces[resolved_qid]
    vq = ds.query_by_id[resolved_qid]
    pool_ids = trace.stage1_ids or trace.ranked_image_ids
    if not pool_ids or not trace.stage1_scores or not trace.rerank_probs:
        raise HTTPException(422, "This run does not include both Stage-1 and Stage-2 rerank scores for simulation.")

    raw_s1 = [trace.stage1_scores.get(cid, 0.0) for cid in pool_ids]
    s_min, s_max = min(raw_s1), max(raw_s1)
    span = s_max - s_min

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for cid in pool_ids:
        s1_raw = trace.stage1_scores.get(cid, 0.0)
        s1_norm = ((s1_raw - s_min) / span) if span > 1e-8 else 0.5
        p_yes = trace.rerank_probs.get(cid)
        sim_ref = trace.max_ref_sims.get(cid, 0.0)
        pen = clone_penalty if sim_ref > clone_threshold else 0.0
        if p_yes is not None:
            fused = (1.0 - alpha) * s1_norm + alpha * p_yes - pen
        else:
            fused = (1.0 - alpha) * s1_norm + alpha * (tail_prior * s1_norm) - pen

        label = "neutral"
        if cid in vq.positive_ids:
            label = "positive"
        elif cid in vq.hard_negative_ids:
            label = "hard_negative"
        elif cid in vq.soft_positives:
            label = "soft_positive"

        scored.append((
            fused,
            cid,
            {
                "image_id": cid,
                "image_url": _image_url(ds.dataset_id, cid),
                "label": label,
                "fused_score": round(fused, 5),
                "s1_norm": round(s1_norm, 5),
                "rerank_prob": round(p_yes, 5) if p_yes is not None else None,
                "penalty": round(pen, 5),
            },
        ))

    scored.sort(key=lambda t: -t[0])
    top_rows = []
    for idx, (_, _, row) in enumerate(scored[:top_k], start=1):
        row["rank"] = idx
        top_rows.append(row)

    sim_eval = evaluate_single_query(
        query_id=vq.query_id,
        ranked_ids=[r["image_id"] for r in top_rows],
        positives=vq.positive_ids,
        hard_negatives=vq.hard_negative_ids,
        stage1_ids=trace.stage1_ids or None,
    )
    return {
        "query_id": vq.query_id,
        "params": {
            "alpha": alpha,
            "clone_penalty": clone_penalty,
            "tail_prior": tail_prior,
            "top_k": top_k,
        },
        "eval": sim_eval.to_dict(),
        "ranked_items": top_rows,
    }


@app.get("/api/compare")
def compare_runs(
    dataset_id: str,
    run_a: str,
    run_b: str,
    category: str = "",
) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
        ra = get_run(run_a)
        rb = get_run(run_b)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    if ra.descriptor.dataset_id != dataset_id or rb.descriptor.dataset_id != dataset_id:
        raise HTTPException(422, "Both runs must belong to the selected dataset.")

    eval_a = ra.eval_records
    eval_b = rb.eval_records
    if category:
        allowed = {q.query_id for q in ds.queries if q.query_category == category}
        eval_a = {k: v for k, v in eval_a.items() if k in allowed}
        eval_b = {k: v for k, v in eval_b.items() if k in allowed}

    preds_a = {k: v.ranked_image_ids for k, v in ra.traces.items()}
    preds_b = {k: v.ranked_image_ids for k, v in rb.traces.items()}
    positives_map = {q.query_id: q.positive_ids for q in ds.queries}
    base_map = {q.query_id: q.base_query_id for q in ds.queries}
    meta_map = {q.query_id: q.to_meta_dict() for q in ds.queries}

    res = compare_two_runs(
        eval_a=eval_a,
        eval_b=eval_b,
        preds_a=preds_a,
        preds_b=preds_b,
        positives_map=positives_map,
        queries_meta=meta_map,
        base_query_map=base_map,
    )
    res["run_a"] = {"run_id": ra.descriptor.run_id, "label": ra.descriptor.label}
    res["run_b"] = {"run_id": rb.descriptor.run_id, "label": rb.descriptor.label}
    # Trim all_diffs to keep payload nimble
    res.pop("all_diffs", None)
    return res


@app.get("/api/compare/query")
def compare_query_side_by_side(
    dataset_id: str,
    run_a: str,
    run_b: str,
    query_id: str,
) -> dict[str, Any]:
    try:
        ds = get_dataset(dataset_id)
        ra = get_run(run_a)
        rb = get_run(run_b)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    qid = ds.resolve_query_id(query_id)
    if not qid:
        raise HTTPException(404, f"Query '{query_id}' not found.")
    vq = ds.query_by_id[qid]

    ta = ra.traces.get(qid)
    tb = rb.traces.get(qid)
    items_a = _annotate_ranked_items(dataset_id, ds, vq, ta, 50) if ta else []
    items_b = _annotate_ranked_items(dataset_id, ds, vq, tb, 50) if tb else []

    rank_in_a = {x["image_id"]: x["rank"] for x in items_a}
    rank_in_b = {x["image_id"]: x["rank"] for x in items_b}
    for x in items_a:
        rb_rank = rank_in_b.get(x["image_id"])
        x["other_rank"] = rb_rank
    for x in items_b:
        ra_rank = rank_in_a.get(x["image_id"])
        x["other_rank"] = ra_rank
        x["vs_a_delta"] = (ra_rank - x["rank"]) if ra_rank is not None else None

    return {
        "query": {
            **vq.to_meta_dict(),
            "reference_images": [
                {"image_id": rid, "image_url": _image_url(dataset_id, rid)}
                for rid in vq.reference_ids
            ],
        },
        "run_a": {
            "run_id": run_a,
            "label": ra.descriptor.label,
            "eval": ra.eval_records[qid].to_dict() if qid in ra.eval_records else None,
            "ranked_items": items_a,
        },
        "run_b": {
            "run_id": run_b,
            "label": rb.descriptor.label,
            "eval": rb.eval_records[qid].to_dict() if qid in rb.eval_records else None,
            "ranked_items": items_b,
        },
    }


@app.post("/api/custom/register_dataset")
def register_custom_dataset(req: RegisterDatasetRequest) -> dict[str, Any]:
    reg = read_custom_registry()
    reg["datasets"] = [d for d in reg["datasets"] if d.get("id") != req.id]
    reg["datasets"].append(req.model_dump())
    write_custom_registry(reg)
    clear_dataset_cache()
    return {"status": "registered", "dataset": req.model_dump()}


@app.post("/api/custom/register_run")
def register_custom_run(req: RegisterRunRequest) -> dict[str, Any]:
    p = Path(req.path)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    if not p.exists():
        raise HTTPException(400, f"Path does not exist: {p}")
    reg = read_custom_registry()
    reg["runs"] = [r for r in reg["runs"] if r.get("id") != req.id]
    reg["runs"].append(req.model_dump())
    write_custom_registry(reg)
    clear_runs_cache()
    return {"status": "registered", "run": req.model_dump()}


@app.post("/api/custom/upload_run")
async def upload_custom_run(
    file: UploadFile = File(...),
    label: str = Form(...),
    dataset_id: str = Form(...),
    notes: str = Form(""),
) -> dict[str, Any]:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "uploaded_run.json").name
    dest = UPLOADS_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)

    # Detect ZIP containing result/submission
    source_kind = "auto"
    inner_member = ""
    if dest.suffix.lower() == ".zip":
        with zipfile.ZipFile(dest) as zf:
            names = zf.namelist()
            res_json = next((n for n in names if n.endswith(".result.json")), "")
            if res_json:
                source_kind = "result_json"
                inner_member = res_json
            elif "submission.csv" in names:
                # Extract submission.csv inside uploads dir
                csv_dest = UPLOADS_DIR / f"{dest.stem}_submission.csv"
                csv_dest.write_bytes(zf.read("submission.csv"))
                dest = csv_dest
                source_kind = "submission_csv"
    elif dest.suffix.lower() == ".csv":
        source_kind = "submission_csv"

    rid = f"custom-{dest.stem.lower()}"
    reg = read_custom_registry()
    reg["runs"] = [r for r in reg["runs"] if r.get("id") != rid]
    reg["runs"].append({
        "id": rid,
        "label": label,
        "dataset_id": dataset_id,
        "path": str(dest),
        "source_kind": source_kind,
        "inner_member": inner_member,
        "notes": notes or f"Uploaded {safe_name}",
    })
    write_custom_registry(reg)
    clear_runs_cache()
    return {"status": "uploaded", "run_id": rid, "path": str(dest)}


@app.get("/api/export/markdown")
def export_markdown_report(
    dataset_id: str,
    run_a: str,
    run_b: str = "",
) -> Response:
    try:
        ds = get_dataset(dataset_id)
        ra = get_run(run_a)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    lines = [
        f"# Visual Error Analysis Report — {ds.label}",
        "",
        f"- **Run A:** `{ra.descriptor.label}` (`{ra.descriptor.run_id}`)",
        f"- **Evaluated queries:** {len(ra.eval_records)}",
        "",
        "## Aggregate Metrics (Run A)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for k, v in ra.computed_metrics.items():
        lines.append(f"| `{k}` | {v} |")

    if run_b:
        rb = get_run(run_b)
        cmp = compare_runs(dataset_id=dataset_id, run_a=run_a, run_b=run_b)
        lines.extend([
            "",
            f"## Head-to-Head Comparison: `{ra.descriptor.label}` vs `{rb.descriptor.label}`",
            "",
            f"- Shared evaluated queries: **{cmp['shared_queries']}**",
            f"- Wins / Losses / Ties (AP@10): **{cmp['outcomes']['b_wins']} / {cmp['outcomes']['b_losses']} / {cmp['outcomes']['ties']}**",
            "",
            "| Metric | Run A | Run B | Delta (B - A) |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for k, d in cmp.get("deltas", {}).items():
            lines.append(f"| `{k}` | {cmp['metrics_a'].get(k, '')} | {cmp['metrics_b'].get(k, '')} | {d:+.5f} |")

        lines.extend(["", "### Top 10 Regressions (Run B < Run A)", ""])
        for row in cmp.get("top_losses", [])[:10]:
            lines.append(
                f"- `{row['query_id']}` ({row['category']}): `{row['instruction']}` — AP@10 `{row['ap10_a']} -> {row['ap10_b']}` (`{row['delta_ap10']:+.4f}`), rank `{row['first_pos_a']} -> {row['first_pos_b']}`"
            )

        lines.extend(["", "### Top 10 Improvements (Run B > Run A)", ""])
        for row in cmp.get("top_wins", [])[:10]:
            lines.append(
                f"- `{row['query_id']}` ({row['category']}): `{row['instruction']}` — AP@10 `{row['ap10_a']} -> {row['ap10_b']}` (`{row['delta_ap10']:+.4f}`), rank `{row['first_pos_a']} -> {row['first_pos_b']}`"
            )

    content = "\n".join(lines) + "\n"
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_analysis_report.md"'},
    )


@app.get("/api/image/{dataset_id}/{image_id:path}")
def serve_image(dataset_id: str, image_id: str) -> Response:
    try:
        ds = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    img_path = ds.image_paths.get(image_id)
    if img_path and img_path.is_file():
        return FileResponse(
            img_path,
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return Response(
        content=_placeholder_svg(image_id),
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=300"},
    )


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("cir_pinpoint_viz.server:app", host="127.0.0.1", port=8010, reload=False)
