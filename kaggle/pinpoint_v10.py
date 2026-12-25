"""Evaluate the frozen V10 LoRA on the 1,000-query PinPoint sample used for V9-C and CORE 2B."""
from __future__ import annotations

from dataclasses import replace
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import shutil
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import torch

from lora_data import read, sha
from lora_v10_plan import settings
from pinpoint_frozen_adapter import FrozenAdapterVerifier
from pinpoint_shared_qwen import TOP_K, make_row, write_json
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.models.shared_qwen import RERANKER_MODEL, RERANKER_REVISION
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import Stage1Record

# Fixed on Visual 1212 before any PinPoint query was scored with V10.
ADAPTER_SHA = "6bec8e19383343c9a23123bcd14d9d51c497c9f251e45bce6002dfd0b5eddeea"
ROUTE = "v10:holistic"


class SampleDataset(PinPointEvalDataset):
    def _resolve_path(self, signature: str) -> str:
        return str(self.root_dir / "images" / f"{signature}.jpg")


def prepare_images(manifest_path: Path, release: Path, preflight: dict[str, Any]) -> None:
    manifest = read(manifest_path)
    if (manifest["missing"] or manifest["image_count"] != preflight["unique_required_images"]
            or manifest["image_ids_sha256"] != preflight["required_images_sha256"]):
        raise ValueError("Wrong PinPoint image bundle")
    images = release / "images"
    images.mkdir(parents=True)
    for name, expected in manifest["release_sha256"].items():
        src = manifest_path.parent / "pinpoint" / name
        if sha(src) != expected:
            raise ValueError(f"Changed release: {name}")
        shutil.copyfile(src, release / name)
    for name, info in sorted(manifest["shards"].items()):
        src = manifest_path.parent / "shards" / name
        if sha(src) != info["sha256"]:
            raise ValueError(f"Changed image shard: {name}")
        with ZipFile(src) as archive:
            members = archive.namelist()
            if len(members) != info["count"] or any(PurePosixPath(p).name != p for p in members):
                raise ValueError(f"Bad image shard layout: {name}")
            archive.extractall(images)
    if len(list(images.glob("*.jpg"))) != manifest["image_count"]:
        raise ValueError("Missing images")


def frozen_adapter(training: Path) -> tuple[Path, dict[str, Any]]:
    summary = read(training / "summary.json")
    adapter = training / "epoch_1"
    state = read(adapter / "state.json")
    visual = summary["evaluation"]["visual_1212_epoch_1"]
    reranker = state["identity"]["shared"]["reranker"]
    if (summary["training_complete"] is not True or summary["fallback_mode"] is not False
            or visual["complete"] is not True or visual["count"] != 1212
            or state["state"]["step"] != summary["steps"] or state["identity"]["config"] != settings()
            or (reranker["model_name"], reranker["revision"]) != (RERANKER_MODEL, RERANKER_REVISION)
            or not summary["adapter_sha256"] == sha(adapter / "adapter_model.safetensors") == ADAPTER_SHA):
        raise ValueError("Unexpected V10 checkpoint, model or recipe")
    return adapter, state


def run(release: Path, inputs: Path, training: Path, out: Path, provenance: dict[str, Any]) -> None:
    adapter, state = frozen_adapter(training)
    config = state["identity"]["shared"]
    prep = read(inputs / "pinpoint_v9c_embedding_preflight.json")
    sample = inputs / "pinpoint_v9c_sample.json"
    shortlist = inputs / "pinpoint_v9c_shortlist.jsonl"
    stage1_sha = sha(shortlist)
    if (sha(sample) != prep["sample_sha256"] or stage1_sha != prep["stage1_sha256"]
            or sha(release / "pinpoint_licensed.parquet") != prep["parquet_sha256"]
            or sha(release / "index_signatures.txt") != prep["index_signatures_sha256"]):
        raise ValueError("PinPoint release, sample or shortlist changed")
    dataset = SampleDataset(release, for_training=False)
    ids = read(sample)["query_ids"]
    queries = {query.query_id: query for query in dataset.queries}
    gallery = {item.image_id for item in dataset.corpus}
    if len(ids) != 1000 or len(set(ids)) != 1000 or not set(ids) <= queries.keys():
        raise ValueError("Wrong PinPoint sample")
    records = []
    images = release / "images"
    for line in shortlist.read_text(encoding="utf-8").splitlines():
        record = Stage1Record.from_json(line)
        candidates = set(record.candidate_ids)
        if (record.reference_ids != queries[record.query_id].reference_ids
                or len(candidates) != len(record.candidate_ids) or len(candidates) != TOP_K
                or not candidates <= gallery or candidates.intersection(record.reference_ids)
                or len(record.stage1_scores) != TOP_K or len(record.max_ref_sims) != TOP_K
                or not all(map(isfinite, (*record.stage1_scores, *record.max_ref_sims)))):
            raise ValueError(f"Invalid frozen shortlist: {record.query_id}")
        records.append(replace(record,
                               reference_paths=[str(images / f"{key}.jpg") for key in record.reference_ids],
                               candidate_paths=[str(images / f"{key}.jpg") for key in record.candidate_ids]))
    if [record.query_id for record in records] != ids:
        raise ValueError("PinPoint query IDs or order differ from V9-C")
    for path in {path for record in records for path in (*record.reference_paths, *record.candidate_paths)}:
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(2)
    pipe = AutonomousCIRPipeline(config, allow_local_fallback=False)
    verifier = FrozenAdapterVerifier(pipe, adapter, state, torch.bfloat16)
    audit = pipe.auditor.verify_all()
    if pipe.fallback_components or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"]):
        raise RuntimeError("Expected fully audited real model inference")
    out.mkdir(parents=True)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    predictions = out / "stage2.jsonl"
    with predictions.open("w", encoding="utf-8", buffering=1) as stream:
        for offset in range(0, len(records), 4):
            batch = records[offset:offset + 4]
            scored = verifier.score(batch)
            for record in batch:
                row = make_row(record, config, stage1_sha, scored[record.query_id], ROUTE, None)
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{ROUTE} reranked {len(rows)}/1000 queries", flush=True)
    seconds = perf_counter() - started
    metrics = {
        method: evaluate_predictions(
            [QueryPrediction(row["query_id"], row[key]) for row in rows],
            {qid: dataset.qrels[qid] for qid in ids}, precision=6,
        )
        for method, key in (("stage1", "stage1_ids"), ("reranker", "verifier_ids"), ("fusion", "image_ids"))
    }
    result = dict(provenance=provenance, valid_for_submission=False, fallback_mode=False,
                  adapter_sha256=sha(adapter / "adapter_model.safetensors"), step=state["state"]["step"],
                  sample_sha256=sha(sample), stage1_sha256=stage1_sha, stage2_sha256=sha(predictions),
                  count=len(rows), parameter_audit=audit, score_seconds=seconds,
                  peak_vram_bytes=torch.cuda.max_memory_allocated(), oom_retries=verifier.ooms, metrics=metrics)
    write_json(out / "metrics_DO_NOT_SUBMIT.json", result)
    for method, values in metrics.items():
        print(ROUTE, "PinPoint", method, values, flush=True)
