"""Read-only dataset and retrieval trace explorer for the local CS419 demo."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import (
    CIRQuery,
    CorpusItem,
    DatasetSplitGuard,
    PinPointTrainingViolationError,
    RetrievalCandidate,
)
from src.evaluation.metrics import hit_rate_at_k
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import Stage1Record, build_gate, fuse_record, gate_decision

ROOT = Path(__file__).resolve().parents[1]
router = APIRouter()
NORMALIZER = QueryNormalizer()


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    label: str
    root: Path
    split: Literal["train", "val", "test1"]
    description: str
    local: bool = False


DATASETS = {
    "demo": DatasetSpec("Demo tổng hợp", ROOT / "data" / "demo_benchmark", "val", "Ca đơn ảnh, đa ảnh, phủ định và diễn đạt lại. Chạy thử trên CPU."),
    "cirr-val": DatasetSpec("CIRR · Val", ROOT / "data" / "CIRR", "val", "Ảnh thật và nhãn đích. Có thể xem lại các lần chạy CIRR đã lưu."),
    "cirr-test1": DatasetSpec("CIRR · Test1", ROOT / "data" / "CIRR", "test1", "Split test công khai của CIRR. Nhãn đích do máy chủ đánh giá giữ."),
    "cirr-train": DatasetSpec("CIRR · Train", ROOT / "data" / "CIRR", "train", "Duyệt ảnh, truy vấn và nhãn của split huấn luyện."),
}


@dataclass(frozen=True, slots=True)
class SavedRun:
    dataset: str
    label: str
    output: str
    score_dirs: tuple[str, ...] = ()
    stage1_dir: str | None = None

    @property
    def directory(self) -> Path:
        return ROOT / "outputs" / self.output


VAL_WORK = "outputs/p0_cirr_val_rerank/work"
PILOT_WORK = "artifacts/cirr_grouped_gate_pilot/work"
RUNS = {
    "pilot-gate": SavedRun("cirr-val", "Pilot holdout · Gate P1", "cirr_grouped_gate_pilot/p1_rerank_gate_margin", (PILOT_WORK,), VAL_WORK),
    "pilot-full": SavedRun("cirr-val", "Pilot holdout · Qwen đủ pool", "cirr_grouped_gate_pilot/bge_qwen_full_top50", (PILOT_WORK,), VAL_WORK),
    "p0-rerank": SavedRun("cirr-val", "P0 · BGE-VL + Qwen (shard 0/14)", "p0_cirr_val_rerank", (VAL_WORK,), VAL_WORK),
    "shard7-gate": SavedRun("cirr-val", "Shard 7/14 · Gate P1", "gate_control_replay_shard7/p1_rerank_gate_margin", (VAL_WORK,), VAL_WORK),
    "shard7-full": SavedRun("cirr-val", "Shard 7/14 · Qwen đủ pool", "gate_control_replay_shard7/bge_qwen_full_top50", (VAL_WORK,), VAL_WORK),
    "val-baseline": SavedRun("cirr-val", "P0 · Kết quả cuối BGE-VL", "p0_cirr_val_stage1"),
    "test1-baseline": SavedRun("cirr-test1", "P0 · Kết quả cuối BGE-VL", "p0_cirr_test1_stage1"),
}


CatalogId = Annotated[str, Field(pattern=r"^[a-z0-9](?:[a-z0-9-]{0,63})$")]


class LocalRun(BaseModel):
    id: CatalogId
    label: str = Field(min_length=1)
    output: str
    work: str | None = None


class LocalDataset(BaseModel):
    id: CatalogId
    label: str = Field(min_length=1)
    root: str
    split: Literal["train", "val", "test1"] = "val"
    description: str = "Dataset được khai báo trên máy này."
    runs: list[LocalRun] = Field(default_factory=list)


class LocalCatalog(BaseModel):
    datasets: list[LocalDataset]


def _scoped_path(value: str, *scopes: str) -> Path:
    path = Path(value)
    if path.anchor:
        raise ValueError(f"Đường dẫn '{value}' phải tương đối với repo.")
    resolved = (ROOT / path).resolve()
    if not any(
        resolved.is_relative_to(ROOT / scope) and resolved != ROOT / scope
        for scope in scopes
    ):
        raise ValueError(f"Đường dẫn '{value}' phải nằm dưới {' hoặc '.join(scopes)}.")
    return resolved


@lru_cache(maxsize=1)
def _catalog_entries() -> tuple[dict[str, DatasetSpec], dict[str, SavedRun]]:
    datasets, runs = DATASETS.copy(), RUNS.copy()
    manifest_path = ROOT / "data" / "explorer_datasets.local.json"
    if not manifest_path.is_file():
        return datasets, runs
    try:
        manifest = LocalCatalog.model_validate_json(manifest_path.read_text(encoding="utf-8-sig"))
        for entry in manifest.datasets:
            if entry.id in datasets:
                raise ValueError(f"ID dataset '{entry.id}' bị trùng.")
            datasets[entry.id] = DatasetSpec(
                entry.label, _scoped_path(entry.root, "data"), entry.split, entry.description, local=True
            )
            for run in entry.runs:
                if run.id in runs:
                    raise ValueError(f"ID lần chạy '{run.id}' bị trùng.")
                output = _scoped_path(run.output, "outputs").relative_to(ROOT / "outputs").as_posix()
                work = (
                    _scoped_path(run.work, "artifacts", "outputs").relative_to(ROOT).as_posix()
                    if run.work else None
                )
                runs[run.id] = SavedRun(entry.id, run.label, output, (work,) if work else (), work)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, f"data/explorer_datasets.local.json: {exc}") from exc
    return datasets, runs


@dataclass(slots=True)
class DatasetView:
    spec: DatasetSpec
    dataset: CIRRDataset
    images: dict[str, CorpusItem]
    queries: dict[str, CIRQuery]
    variants: Counter[str]


class BrowseDataset(CIRRDataset):
    """Read the local manifests without touching every image at startup."""

    def _resolve_image_path(self, rel_path: str) -> str:
        return str(self.root_dir / rel_path.lstrip("./"))


@lru_cache(maxsize=4)
def _view(key: str) -> DatasetView:
    spec = _catalog_entries()[0].get(key)
    if spec is None:
        raise HTTPException(404, "Dataset không tồn tại.")
    try:
        if spec.local:
            DatasetSplitGuard.assert_trainable(f"{key} {spec.label}", spec.root)
        dataset = BrowseDataset(spec.root, split=spec.split)
        if spec.local:
            DatasetSplitGuard.assert_no_eval_overlap(key, (item.image_id for item in dataset.corpus))
    except PinPointTrainingViolationError as exc:
        raise HTTPException(403, "Explorer không mở dataset chỉ dành cho đánh giá cuối.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Dataset chưa có trên máy chạy explorer.") from exc
    return DatasetView(
        spec, dataset,
        {item.image_id: item for item in dataset.corpus},
        {query.query_id: query for query in dataset.queries},
        Counter(query.base_query_id for query in dataset.queries if query.base_query_id),
    )


def _image(view: DatasetView, key: str, image_id: str) -> dict[str, Any]:
    item = view.images.get(image_id)
    return {
        "id": image_id,
        "title": item.metadata.get("title", image_id) if item else image_id,
        "url": f"/api/explorer/{key}/image/{quote(image_id, safe='')}" if item else None,
    }


def _flags(view: DatasetView, query: CIRQuery) -> dict[str, bool]:
    normalized = NORMALIZER.normalize(query.modification_text)
    return {
        "multi": query.is_multi_image,
        "negation": normalized.has_negation or normalized.is_swap_or_remove,
        "paraphrase": bool(query.base_query_id and view.variants[query.base_query_id] > 1),
    }


def _query_row(view: DatasetView, query: CIRQuery) -> dict[str, Any]:
    return {
        "id": query.query_id,
        "text": query.modification_text,
        "reference_ids": query.reference_ids,
        "flags": _flags(view, query),
    }


def _outcome(positives: set[str], ranked_ids: list[str] | None) -> dict[str, Any]:
    first_hit = next(
        (rank for rank, image_id in enumerate(ranked_ids or (), 1) if image_id in positives),
        None,
    )
    return {
        "labeled": bool(positives),
        "available": len(ranked_ids) if ranked_ids is not None else None,
        "first_hit": first_hit,
    }


def _run(key: str, run_id: str) -> SavedRun:
    run = _catalog_entries()[1].get(run_id)
    if run is None or run.dataset != key or not (run.directory / "results.jsonl").is_file():
        raise HTTPException(404, "Lần chạy này không có trong dataset đã chọn.")
    return run


def _version(path: Path) -> tuple[Path, int, int]:
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=24)
def _offsets(path: Path, size: int, modified: int) -> dict[str, int]:
    offsets: dict[str, int] = {}
    with path.open("rb") as file:
        while line := file.readline():
            if line.strip():
                offsets[str(json.loads(line)["query_id"])] = file.tell() - len(line)
    return offsets


def _row(path: Path, query_id: str) -> dict[str, Any] | None:
    offset = _offsets(*_version(path)).get(query_id)
    if offset is None:
        return None
    with path.open("rb") as file:
        file.seek(offset)
        return json.loads(file.readline())


@lru_cache(maxsize=4)
def _saved_rankings(path: Path, size: int, modified: int) -> dict[str, list[str]]:
    with path.open("rb") as file:
        rows = (json.loads(line) for line in file if line.strip())
        return {
            str(row["query_id"]): [str(image_id) for image_id in row["candidate_ids"]]
            for row in rows
        }


def _run_rankings(view: DatasetView, run: SavedRun) -> dict[str, list[str]]:
    try:
        rankings = _saved_rankings(*_version(run.directory / "results.jsonl"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, "File results.jsonl của lần chạy không hợp lệ.") from exc
    if view.spec.local and any(
        query_id not in view.queries or any(image_id not in view.images for image_id in ids)
        for query_id, ids in rankings.items()
    ):
        raise HTTPException(422, "File kết quả chứa ID truy vấn hoặc ID ảnh ngoài dataset đã chọn.")
    return rankings


@lru_cache(maxsize=24)
def _hash(path: Path, size: int, modified: int) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _verified(path: Path, digest: str | None) -> bool:
    return bool(digest and path.is_file() and _hash(*_version(path)) == digest)


def _saved_stages(
    view: DatasetView, run: SavedRun, query: CIRQuery, final_ids: list[str],
    metadata: dict[str, Any],
) -> tuple[
    Stage1Record | None, dict[str, float] | None, dict[str, float], str | None, str | None
]:
    checks = metadata.get("cache_integrity") or {}
    if run.stage1_dir is None:
        return None, None, {}, None, "Lần chạy này chỉ có thứ hạng cuối đã lưu."
    stage_path = ROOT / run.stage1_dir / "stage1.jsonl"
    if not _verified(stage_path, checks.get("stage1_sha256")):
        return None, None, {}, None, "Không xác minh được cache Stage 1. Xem thứ hạng cuối đã lưu."
    raw_record = _row(stage_path, query.query_id)
    if raw_record is None:
        return None, None, {}, None, "Không tìm thấy truy vấn này trong cache Stage 1."
    record = Stage1Record(**raw_record)
    if view.spec.local and (
        record.reference_ids != query.reference_ids
        or any(image_id not in view.images for image_id in record.candidate_ids)
    ):
        return None, None, {}, None, "Cache Stage 1 không khớp dataset. Xem thứ hạng cuối đã lưu."

    run_config = metadata.get("run_config", {})
    config_path = ROOT / "configs" / Path(run_config.get("config_path") or "").name
    if not _verified(config_path, run_config.get("config_sha256")):
        return record, None, {}, None, "Cấu hình gốc đã đổi hoặc không còn. Xem Stage 1 và thứ hạng cuối đã lưu."
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not config.get("reranker", {}).get("enabled", True):
        return record, {}, {}, None, "Lần chạy này tắt reranker."
    gate, gate_enabled = build_gate(config)
    count, reason = gate_decision(record, gate, gate_enabled)
    required = record.candidate_ids[:count]
    scores: dict[str, float] = {}
    for folder in run.score_dirs:
        for path in (ROOT / folder).glob("rerank_scores.*.jsonl"):
            if _hash(*_version(path)) not in checks.get("rerank_scores_sha256", ()):
                continue
            row = _row(path, query.query_id)
            if row and row.get("stage1_run") == checks["stage1_sha256"]:
                scores.update(row["scores"])
    if not all(image_id in scores for image_id in required):
        return record, None, {}, None, "Cache thiếu điểm rerank hợp lệ cho truy vấn này."
    selected = {image_id: scores[image_id] for image_id in required}
    replay = fuse_record(record, selected, config.get("fusion", {}), len(final_ids))
    if [candidate.image_id for candidate in replay] != final_ids:
        return record, None, {}, None, "Thứ hạng tái hiện khác bản đã lưu. Xem Stage 1 và thứ hạng cuối đã lưu."
    final_scores = {candidate.image_id: candidate.final_score for candidate in replay}
    return record, selected, final_scores, reason, None


@lru_cache(maxsize=1)
def _demo_pipeline() -> AutonomousCIRPipeline:
    pipeline = AutonomousCIRPipeline({
        "retriever": {
            "backbone_name": "lightweight_local",
            "device": "cpu",
            "dag_head": {"enabled": True, "checkpoint_path": None},
        },
        "index": {"backend": "numpy"},
        "reranker": {
            "model_name": "lightweight_local_reranker",
            "adaptive_gate": {"enabled": False},
        },
    })
    pipeline.build_gallery_index(_view("demo").dataset.corpus)
    return pipeline


@lru_cache(maxsize=8)
def _demo_trace(
    query_id: str,
) -> tuple[Stage1Record, dict[str, float], str | None, list[RetrievalCandidate]]:
    pipeline = _demo_pipeline()
    record = pipeline.run_stage1(_view("demo").queries[query_id], top_k=20)
    scores, _, reason = pipeline.rerank_record(record)
    candidates = fuse_record(record, scores, pipeline.cfg.get("fusion", {}), 20)
    return record, scores, reason, candidates


@router.get("/explorer", include_in_schema=False)
def explorer_page() -> FileResponse:
    return FileResponse(ROOT / "app" / "explorer_assets" / "index.html")


@router.get("/api/explorer/catalog")
def catalog() -> dict[str, Any]:
    return {
        "datasets": [
            {"id": key, "label": spec.label, "description": spec.description,
             "available": spec.root.is_dir()}
            for key, spec in _catalog_entries()[0].items()
        ],
        "pinpoint_present": (ROOT / "data" / "pinpoint").is_dir(),
    }


@router.get("/api/explorer/{key}/overview")
def overview(key: str) -> dict[str, Any]:
    view = _view(key)
    return {
        "images": len(view.images),
        "queries": len(view.queries),
        "labeled_queries": len(view.dataset.qrels),
        "runs": [
            {"id": run_id, "label": run.label}
            for run_id, run in _catalog_entries()[1].items()
            if run.dataset == key and (run.directory / "results.jsonl").is_file()
        ],
    }


@router.get("/api/explorer/{key}/image/{image_id}")
def image(key: str, image_id: str) -> FileResponse:
    view = _view(key)
    item = view.images.get(image_id)
    if item is None:
        raise HTTPException(404, "Ảnh không có trong gallery.")
    path = Path(item.image_path).resolve()
    if not path.is_relative_to(view.spec.root.resolve()) or not path.is_file():
        raise HTTPException(404, "Tệp ảnh không có trong thư mục dataset.")
    return FileResponse(path)


@router.get("/api/explorer/{key}/gallery")
def gallery(
    key: str, q: str = Query("", max_length=200),
    offset: int = Query(0, ge=0), limit: int = Query(12, ge=1, le=60),
) -> dict[str, Any]:
    view = _view(key)
    needle = q.strip().casefold()
    ids = [
        item.image_id for item in view.images.values()
        if needle in item.image_id.casefold() or needle in str(item.metadata.get("title", "")).casefold()
    ]
    return {"total": len(ids), "items": [_image(view, key, image_id) for image_id in ids[offset:offset + limit]]}


@router.get("/api/explorer/{key}/queries")
def queries(
    key: str, q: str = Query("", max_length=200),
    scenario: Literal["all", "single", "multi", "negation", "paraphrase"] = "all",
    run: str | None = None, covered: bool = True,
    outcome: Literal["all", "hit", "miss"] = "all",
    top_k: int = Query(8, ge=1, le=50),
    offset: int = Query(0, ge=0), limit: int = Query(12, ge=1, le=60),
) -> dict[str, Any]:
    view = _view(key)
    needle = q.strip().casefold()
    rankings = {}
    if run:
        rankings = _run_rankings(view, _run(key, run))
    elif key == "demo":
        rankings = {
            query_id: [candidate.image_id for candidate in _demo_trace(query_id)[3]]
            for query_id in view.queries
        }
    matches = []
    for item in view.queries.values():
        if run and covered and item.query_id not in rankings:
            continue
        if needle not in item.query_id.casefold() and needle not in item.modification_text.casefold():
            continue
        if scenario == "single" and item.is_multi_image:
            continue
        if scenario not in ("all", "single") and not _flags(view, item)[scenario]:
            continue
        if outcome != "all":
            judgment = view.dataset.qrels.get(item.query_id)
            ranked = rankings.get(item.query_id)
            if judgment is None or not judgment.positive_ids or not ranked:
                continue
            hit = bool(hit_rate_at_k(ranked, judgment.positive_ids, top_k))
            if hit != (outcome == "hit"):
                continue
        matches.append(item)
    page = []
    for item in matches[offset:offset + limit]:
        judgment = view.dataset.qrels.get(item.query_id)
        page.append({
            **_query_row(view, item),
            "outcome": _outcome(judgment.positive_ids if judgment else set(), rankings.get(item.query_id)),
        })
    return {"total": len(matches), "items": page}


@router.get("/api/explorer/{key}/queries/{query_id}")
def query_details(key: str, query_id: str, run: str | None = None) -> dict[str, Any]:
    view = _view(key)
    query = view.queries.get(query_id)
    if query is None:
        raise HTTPException(404, "Truy vấn không có trong dataset.")
    normalized = NORMALIZER.normalize(query.modification_text)
    judgment = view.dataset.qrels.get(query_id)
    positives = sorted(judgment.positive_ids) if judgment else []
    negatives = sorted(judgment.hard_negative_ids) if judgment else []
    record, scores, reason, note = None, None, None, None
    final_ids: list[str] = []
    final_scores: dict[str, float] = {}
    mode = "inspect"
    source = None

    if key == "demo":
        record, scores, reason, candidates = _demo_trace(query_id)
        final_ids = [candidate.image_id for candidate in candidates]
        final_scores = {candidate.image_id: candidate.final_score for candidate in candidates}
        mode = "demo"
    elif run:
        saved = _run(key, run)
        saved_ids = _run_rankings(view, saved).get(query_id)
        diag_path = saved.directory / "pipeline_diagnostics.json"
        metadata = json.loads(diag_path.read_bytes()) if diag_path.is_file() else {}
        source = {
            "results": f"outputs/{saved.output}/results.jsonl",
            "diagnostics": f"outputs/{saved.output}/pipeline_diagnostics.json" if metadata else None,
            "config": (metadata.get("run_config") or {}).get("config_path"),
            "subset": (metadata.get("query_subset") or {}).get("num_queries"),
            "shard": (metadata.get("query_subset") or {}).get("shard"),
        }
        if saved_ids is not None:
            mode = "saved"
            final_ids = saved_ids
            if metadata.get("model_mode", {}).get("fallback_mode"):
                mode = "fallback"
            record, scores, final_scores, reason, note = _saved_stages(
                view, saved, query, final_ids, metadata
            )
        else:
            note = "Lần chạy đã chọn chưa có kết quả cho truy vấn này."

    first = dict(zip(record.candidate_ids, record.stage1_scores)) if record else {}
    rerank_ids = sorted(scores, key=scores.get, reverse=True) if scores else []
    first_ranks = {image_id: rank for rank, image_id in enumerate(first, 1)}
    rerank_ranks = {image_id: rank for rank, image_id in enumerate(rerank_ids, 1)}
    final_ranks = {image_id: rank for rank, image_id in enumerate(final_ids, 1)}
    candidates = [
        {
            **_image(view, key, image_id),
            "relation": "positive" if image_id in positives else "negative" if image_id in negatives else None,
            "stage1_rank": first_ranks.get(image_id),
            "stage1_score": first.get(image_id),
            "rerank_rank": rerank_ranks.get(image_id),
            "rerank_score": scores.get(image_id) if scores else None,
            "final_rank": final_ranks.get(image_id),
            "final_score": final_scores.get(image_id),
        }
        for image_id in dict.fromkeys([*first, *final_ids])
    ]
    return {
        **_query_row(view, query),
        "canonical_text": normalized.canonical_text,
        "references": [_image(view, key, image_id) for image_id in query.reference_ids],
        "positives": [_image(view, key, image_id) for image_id in positives],
        "negatives": [_image(view, key, image_id) for image_id in negatives],
        "labeled": judgment is not None,
        "paraphrases": [
            {"id": other.query_id, "text": other.modification_text}
            for other in view.queries.values()
            if query.base_query_id and other.base_query_id == query.base_query_id and other.query_id != query_id
        ],
        "trace": {
            "mode": mode, "note": note, "stage1_count": len(first) if record else None,
            "rerank_count": len(scores) if scores is not None else None,
            "final_count": len(final_ids), "gate_reason": reason, "candidates": candidates,
            "source": source,
            "outcomes": {
                "stage1": _outcome(set(positives), record.candidate_ids if record else None),
                "final": _outcome(set(positives), final_ids if mode != "inspect" else None),
            },
        },
    }
