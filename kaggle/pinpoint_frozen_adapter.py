"""Resumable PinPoint evaluation of frozen adapters on fixed Stage 1 candidates."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

from lora_data import read, sha
from pinpoint_shared_qwen import (
    PINPOINT_QUERIES, TOP_K, export_rankings, finalize_rankings, load_corpus, make_row,
    predictions_from_rows, strip_runtime_keys, write_json,
)
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import Stage1Record
from src.submission.codabench_exporter import validate_predictions

STAGE1 = "2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c"
PARENT = "d049570b2a7800ec6a88a78dafbf6951c5dc0154fec5b251c7580fbf2d5a6b24"
STAGE1_SOURCE = "cs419-pinpoint-lora-v5-resume"
TOTAL_PARAMETERS = 3_554_374_656


@dataclass(frozen=True, slots=True)
class FrozenCheckpoint:
    folder: str
    step: int
    state_sha256: str
    weights_sha256: str
    route: str


def checkpoint(root: Path, cfg: dict[str, Any], method: FrozenCheckpoint) -> tuple[Path, dict[str, Any]]:
    matches = [p for p in root.rglob(f"cir_reranker/{method.folder}/state.json")
               if sha(p) == method.state_sha256]
    if len(matches) != 1:
        raise ValueError(f"Expected the pinned checkpoint for {method.route} at step {method.step}")
    path = matches[0].parent
    state = read(matches[0])
    if (state["state"]["step"] != method.step
            or state["files"]["adapter_model.safetensors"] != method.weights_sha256
            or any(sha(path / name) != digest for name, digest in state["files"].items())
            or strip_runtime_keys(cfg) != strip_runtime_keys(state["identity"]["shared"])):
        raise ValueError("Invalid adapter or Shared Qwen configuration")
    return path, state


def shortlist(folder: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    if sha(folder / "run.json") != PARENT or sha(folder / "stage1.jsonl") != STAGE1:
        raise ValueError("Unknown Stage 1 snapshot")
    source = read(folder / "run.json")
    shared = strip_runtime_keys(source["config"])
    # The pinned archive records the old reranker identity alongside the shared config.
    shared["shared_qwen"].pop("pinpoint_lora_v5")
    if (shared != strip_runtime_keys(cfg) or source["fallback_mode"] is not False
            or source["stage1"]["stage1_sha256"] != STAGE1 or not source["complete"]):
        raise ValueError("Incompatible Stage 1 method")
    return source


def read_progress(folder: Path, identity: dict[str, Any], records: list[Stage1Record],
                  route: str) -> list[dict[str, Any]]:
    """Accept only a verified prefix generated for this run identity."""
    progress = read(folder / "progress.json")
    count = progress["count"]
    if progress["identity"] != identity or not 0 <= count <= len(records):
        raise ValueError("Incompatible PinPoint progress")
    digest = hashlib.sha256()
    rows = []
    with (folder / "stage2.jsonl").open("rb") as stream:
        for record in records[:count]:
            line = stream.readline()
            digest.update(line)
            row = json.loads(line)
            if (row["query_id"] != record.query_id or row["route"] != route or row["fallback"] is not False
                    or row["stage1_sha256"] != STAGE1 or row["stage1_ids"] != record.candidate_ids
                    or set(row["image_ids"]) != set(record.candidate_ids)):
                raise ValueError("Damaged or foreign Stage 2 row")
            rows.append(row)
    if digest.hexdigest() != progress["sha256"]:
        raise ValueError("Stage 2 progress digest mismatch")
    return rows


class FrozenAdapterVerifier:
    """Score candidate batches with a frozen adapter and retry on GPU OOM."""

    def __init__(self, pipeline: Any, path: Path, state: dict[str, Any], dtype: Any) -> None:
        import torch
        from lora_train import attach, load_adapter
        from lora_vision import Scorer, batches

        self.cfg = state["identity"]["config"]
        self.model = attach(pipeline, self.cfg)
        load_adapter(self.model, path, state["identity"])
        self.model.requires_grad_(False).eval()
        self.reranker = pipeline.reranker
        self.ooms = 0
        self.chunk_sizes: Counter[int] = Counter()
        self.tokens, self.limit = 16384, 32
        self.cache = None

        class PrefetchScorer(Scorer):
            def cpu_batch(self, chunk: list[Any], images: dict[str, Any]) -> Any:
                paths = [path for pair in chunk for path in pair.images]
                unique = list(dict.fromkeys(p for p in paths if p not in images))
                images.update(zip(unique, self.pool.map(self.fetch, unique), strict=True))
                return self.processor(text=[self.prompt(p)[0] for p in chunk],
                                      images=[images[p] for p in paths], padding=True, pad_to_multiple_of=8,
                                      do_resize=False, return_tensors="pt")

            def score(self, pairs: list[Any], cache: Any, budget: int, limit: int) -> Any:
                # Reuse decoded references, never approximate hidden states or alter image resolution.
                lengths = [len(self.prompt(p)[1]) + len(p.images) * (self.r.max_pixels // 1024 - 1) for p in pairs]
                chunks = [[pairs[i] for i in indices] for indices in batches(lengths, budget, limit)]
                images: dict[str, Any] = {}
                pending = self.staging.submit(self.cpu_batch, chunks[0], images)
                for i, chunk in enumerate(chunks):
                    batch = pending.result().to("cuda")
                    if i + 1 < len(chunks):
                        pending = self.staging.submit(self.cpu_batch, chunks[i + 1], images)
                    with torch.autocast("cuda", dtype=dtype):
                        hidden = self.model(**batch, use_cache=False).last_hidden_state[:, -1]
                    yield chunk, hidden.float() @ self.weight, 0, 0

        self.scorer = PrefetchScorer(self.reranker, self.cfg, {})


    def score(self, records: list[Any]) -> dict[str, dict[str, float]]:
        import torch

        while True:
            try:
                return self._forward(records)
            except torch.cuda.OutOfMemoryError:
                if self.limit <= 1:
                    raise
                self.ooms += 1
                self.limit //= 2
                self.tokens = max(2048, self.tokens // 2)
                print("Retry same queries at", self.tokens, self.limit, flush=True)
            torch.cuda.empty_cache()

    def _forward(self, records: list[Any]) -> dict[str, dict[str, float]]:
        import torch
        from lora_vision import Pair

        pairs = [Pair((r.query_id, cid), (*r.reference_paths, path), r.canonical_text)
                 for r in records for cid, path in zip(r.candidate_ids, r.candidate_paths, strict=True)]
        scores: dict[str, dict[str, float]] = {r.query_id: {} for r in records}
        keys, chunks = [], []
        with torch.inference_mode():
            for chunk, logits, _, _ in self.scorer.score(pairs, self.cache, self.tokens, self.limit):
                self.chunk_sizes[len(chunk)] += 1
                keys.extend(p.key for p in chunk)
                chunks.append(logits.sigmoid())
            # Synchronize once for the group, restoring IDs after token-length sorting.
            for (qid, cid), prob in zip(keys, torch.cat(chunks).tolist(), strict=True):
                if not 0 <= prob <= 1 or cid in scores[qid]:
                    raise ValueError("Invalid verifier output")
                scores[qid][cid] = prob
        return scores


def worker(cfg: dict[str, Any], adapter: tuple[Path, dict[str, Any]]) -> tuple[Any, FrozenAdapterVerifier]:
    import torch

    pipe = AutonomousCIRPipeline(cfg, allow_local_fallback=False)
    verifier = FrozenAdapterVerifier(pipe, *adapter, getattr(torch, cfg["reranker"]["dtype"]))
    audit = pipe.auditor.to_dict()
    if (pipe.fallback_components or not audit["compliant"] or audit["total_parameters"] != TOTAL_PARAMETERS
            or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"])):
        raise RuntimeError("PinPoint adapter parameter audit failed")
    return pipe, verifier


def score(pipe: Any, verifier: FrozenAdapterVerifier, records: list[Stage1Record],
          cfg: dict[str, Any], route: str) -> list[dict[str, Any]]:
    start = time.monotonic()
    scores = verifier.score(records)
    rows = [make_row(r, cfg, STAGE1, scores[r.query_id], route, None) for r in records]
    ms = round((time.monotonic() - start) * 1000 / len(rows), 3)
    for row in rows:
        row["rerank_fusion_ms"] = ms
        pipe.profiler.record_query(ms, TOP_K)
    return rows


def run(root: Path, inputs: Path, work: Path, cfg: dict[str, Any], provenance: dict[str, Any],
        deadline: float, resume: bool, *, method: FrozenCheckpoint,
        query_ids: list[str] | None = None) -> None:
    import torch

    start = time.monotonic()
    if (work / "export").exists():
        raise FileExistsError("Choose a fresh output folder to avoid reusing a previous export.")
    work.mkdir(parents=True, exist_ok=True)
    adapter = checkpoint(inputs, cfg, method)
    parent, = [p.parent for p in inputs.rglob("pinpoint_shared_qwen/run.json") if sha(p) == PARENT]
    source = shortlist(parent, cfg)
    if (sha(root / "pinpoint_licensed.parquet") != source["parquet_sha256"]
            or sha(root / "index_signatures.txt") != source["index_signatures_sha256"]
            or provenance["checkpoint_manifest_sha256"] != source["checkpoint_manifest_sha256"]):
        raise ValueError("The PinPoint release or backbone changed")
    ds = PinPointEvalDataset(root, for_training=False)
    corpus, missing = load_corpus(ds)
    if missing != source["gallery_missing"] or len(ds.queries) != PINPOINT_QUERIES:
        raise ValueError("PinPoint query or gallery mismatch")
    paths = {item.image_id: item.image_path for item in corpus}
    queries = sorted(ds.queries, key=lambda q: q.query_id)
    selected = set(query_ids) if query_ids is not None else None
    if selected is not None and (not selected or len(selected) != len(query_ids)
                                 or not selected <= {q.query_id for q in queries}):
        raise ValueError("Invalid PinPoint subset")
    records = []
    with (parent / "stage1.jsonl").open(encoding="utf-8") as stream:
        for line, q in zip(stream, queries, strict=True):
            r = Stage1Record.from_json(line)
            if (q.query_id != r.query_id or list(q.reference_ids) != r.reference_ids
                    or len(r.candidate_ids) != TOP_K or len(set(r.candidate_ids)) != TOP_K):
                raise ValueError(f"Stage 1 mismatch at {q.query_id}")
            if selected is None or q.query_id in selected:
                records.append(replace(r, reference_paths=list(q.reference_paths),
                                       candidate_paths=[paths[c] for c in r.candidate_ids]))
    if selected is None:
        shutil.copyfile(parent / "stage1.jsonl", work / "stage1.jsonl")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expected one native BF16 GPU")
    dtype = cfg["reranker"]["dtype"]
    identity = dict(source_sha256=provenance["source_sha256"], stage1_sha256=STAGE1,
                    adapter_sha256=method.weights_sha256, step=method.step, dtype=dtype,
                    state_sha256=method.state_sha256, parent_sha256=PARENT)
    if selected is not None:
        identity["partition_sha256"] = provenance["partition_sha256"]
        identity["part"] = provenance["part"]
    rows: list[dict[str, Any]] = []
    if resume:
        progress, = inputs.rglob(f"{work.name}/progress.json")
        rows = read_progress(progress.parent, identity, records, method.route)
    reused = len(rows)
    print(f"Verified {len(records)} Stage 1 queries for {method.route}; reusing {reused} rows", flush=True)
    pipe, verifier = worker(cfg, adapter)
    audit = pipe.auditor.to_dict()
    run_info = dict(**provenance, identity=identity, config=cfg, compliance_audit=audit, complete=False,
                    valid_for_submission=False, fallback_mode=False, labels_scored=False,
                    model_mode=dict(fallback_mode=False, valid_for_submission=False),
                    purpose=f"Evaluation of {method.route} on frozen Stage 1 candidates",
                    stage1_sha256=STAGE1,
                    gallery_missing=missing, original_indexing=source["gallery_index"],
                    gpu=torch.cuda.get_device_name(0), reused=reused, planned=len(records))
    write_json(work / "run.json", run_info)
    pipe.profiler.start_session()
    digest = hashlib.sha256()
    step = 4
    with (work / "stage2.jsonl").open("wb") as stream:
        def append(row: dict[str, Any]) -> None:
            line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
            stream.write(line)
            digest.update(line)

        def persist() -> None:
            stream.flush()
            write_json(work / "progress.json", dict(identity=identity, count=len(rows), sha256=digest.hexdigest()))

        for row in rows:
            append(row)
        persist()
        for offset in range(reused, len(records), step):
            if time.monotonic() >= deadline:
                break
            try:
                group = score(pipe, verifier, records[offset:offset + step], cfg, method.route)
            except Exception as exc:
                if not rows:
                    raise
                run_info["interruption"] = f"{type(exc).__name__}: {exc}"[:500]
                print("Saving prefix after", run_info["interruption"], flush=True)
                break
            for row in group:
                append(row)
            rows.extend(group)
            persist()
            if offset == reused or (offset // 100 != len(rows) // 100) or len(rows) == len(records):
                print(f"{method.route} {len(rows)}/{len(records)}; {deadline-time.monotonic():.0f}s to soft stop",
                      flush=True)
    profile = dict(profiler=pipe.profiler.end_session(), ooms=verifier.ooms, tokens=verifier.tokens,
                   limit=verifier.limit, chunks=dict(verifier.chunk_sizes))
    run_info.update(complete=len(rows) == len(records), count=len(rows), profile=profile,
                    stage2_sha256=digest.hexdigest(), wall_seconds=time.monotonic()-start)
    write_json(work / "run.json", run_info)
    if not rows:
        raise RuntimeError("No completed queries")
    checked = read_progress(work, identity, records, method.route)
    ids = [r.query_id for r in records[:len(checked)]]
    predictions = predictions_from_rows(checked)
    if selected is None and run_info["complete"]:
        finalize_rankings(work, run_info, checked, [q.query_id for q in queries], set(paths))
        write_json(work / "run.json", run_info)
    else:
        validate_predictions(predictions, ids, min_k=TOP_K, max_k=TOP_K)
        export_rankings(work, checked)
    metrics = evaluate_predictions(predictions, {qid: ds.qrels[qid] for qid in ids}, precision=6)
    result = dict(count=len(ids), planned=len(records), complete=run_info["complete"],
                  valid_for_submission=run_info["valid_for_submission"], metrics={"fused": metrics}, identity=identity,
                  stage2_sha256=digest.hexdigest())
    metrics_name = "pinpoint_metrics.json" if selected is None else "shard_metrics_DO_NOT_SUBMIT.json"
    write_json(work / (metrics_name if run_info["complete"] else "partial_metrics_DO_NOT_SUBMIT.json"), result)
    run_info["labels_scored"] = True
    write_json(work / "run.json", run_info)
    print("Saved PinPoint", result, flush=True)
