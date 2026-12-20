"""Offline CIRR val comparison with a byte-identical stage-one pool across methods."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_qwen_benchmark import load_gallery, write_json, write_line
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.stages import Stage1Record, fuse_record, stage1_fingerprint
from src.training.merit_lora import build_verifier

POOL = "27b7050e9561942076e7f2f93eede8d69556ea7cffdc0f64d4f14b5cfd7b0dc0"
ADAPTER_CONFIG = "95af21e47fe1d0adec12301c13095943c975773783f88959ff4a6c5737827075"
WEIGHTS = {
    "pairwise": "fa2e05716bd76e466ec819b8b4632fa8b03fa88a6935fffceeade740e7ae0199",
    "hybrid": "52a1eb20aa60803c4dba7c2a2c7faf9cafa45492a2b6f34f314410aedf745837",
    "bce": "9cec20c919560c0b075c2093c6ebd9a13bd9bfb3dc0fe9cafcd0e779d0d8dfe5",
}


def check(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path}")


def run(inputs: Path, out: Path, shard: int, provenance: dict[str, Any],
        mixture: dict[str, str] | None = None) -> None:
    from src.models.param_auditor import PipelineComplianceAuditor
    from src.models.reranker import CrossModalReranker
    from src.models.shared_qwen import EMBEDDING_PARAMETERS, SHARED_TOKEN_PARAMETERS, SHARED_VISION_PARAMETERS

    out.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/shared_qwen_huy_phuc.yaml").read_text())
    pool, = inputs.rglob("cirr_condition_compare/stage1.jsonl")
    check(pool, POOL)
    original = json.loads((pool.parent / "run.json").read_text())
    if original["fallback_mode"] or stage1_fingerprint(original["config"]) != stage1_fingerprint(cfg):
        raise ValueError("Unexpected stage-one configuration")
    captions, = inputs.rglob("cap.rc2.val.json")
    check(captions, original["val_captions_sha256"])
    root = captions.parent.parent
    corpus, digest = load_gallery(root, "val")
    if digest != original["gallery_split_sha256"]:
        raise ValueError("Gallery mismatch")
    paths = {item.image_id: item.image_path for item in corpus}
    ds = CIRRDataset(root, split="val", for_training=False)
    records = [Stage1Record.from_json(line) for line in pool.read_text().splitlines()]
    if len(records) != 4181 or len(ds.qrels) != 4181 or {r.query_id for r in records} != ds.qrels.keys():
        raise ValueError("Expected exactly the labeled CIRR val queries")
    records = records[shard::2]
    for r in records:
        if len(r.candidate_ids) != 50 or len(set(r.candidate_ids)) != 50:
            raise ValueError("Invalid shortlist")
        r.reference_paths = [paths[i] for i in r.reference_ids]
        r.candidate_paths = [paths[i] for i in r.candidate_ids]
    labels = {r.query_id: ds.qrels[r.query_id] for r in records}
    write_json(out / "targets.json", {k: sorted(v.positive_ids) for k, v in labels.items()})
    adapters = {}
    weights = mixture or WEIGHTS
    for name, sha in weights.items():
        directory = name if mixture else f"merit_{name}"
        folder, = inputs.rglob(f"{directory}/run.json")
        folder = folder.parent
        if name == "hybrid":
            folder = folder / "epoch_2"
        adapters[name] = folder / "adapter"
        check(adapters[name] / "adapter_config.json", ADAPTER_CONFIG)
        check(adapters[name] / "adapter_model.safetensors", sha)
    run_info = dict(provenance, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    pool_sha256=POOL, adapters=weights, shard=shard, queries=len(records),
                    valid_for_submission=False, fallback_mode=False, methods={})
    rc = cfg["reranker"]
    batch = original["config"]["reranker"]["batch_size"]
    for name in (list(weights) if mixture else ["base", *weights]):
        if name == "base":
            verifier = CrossModalReranker(model_name=rc["model_name"], revision=rc["revision"],
                                         dtype=rc["dtype"], device="cuda", allow_fallback=False,
                                         instruction=rc["instruction"], min_pixels=rc["min_pixels"],
                                         max_pixels=rc["max_pixels"])
            auditor = PipelineComplianceAuditor()
            auditor.register_component("Verifier", rc["model_name"], rc["model_license"],
                                       rc["expected_params"], verifier.torch_module)
            auditor.register_component("Stage-1 private decoder (reserved)", "Shared Qwen", rc["model_license"],
                                       EMBEDDING_PARAMETERS - SHARED_TOKEN_PARAMETERS - SHARED_VISION_PARAMETERS)
            audit = auditor.verify_all()
            adapter = None
        else:
            verifier, adapter, audit = build_verifier(rc, {}, adapters[name])
            adapter.eval()
        if verifier.using_fallback or audit["total_parameters"] != (3536942080 if name == "base" else 3538547712):
            raise ValueError("Unexpected model mode or audit")
        verifier.batch_size = batch
        verifier.prefetch_batches = True
        torch.cuda.reset_peak_memory_stats()
        predictions, timings = [], []
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            for i, r in enumerate(records):
                start = time.perf_counter()
                p = verifier.score_candidates(r.reference_paths, r.canonical_text, r.candidate_paths)
                if p.shape != (50,) or not np.isfinite(p).all():
                    raise ValueError("Incomplete verifier output")
                probs = dict(zip(r.candidate_ids, p.tolist(), strict=True))
                ranked = [c.image_id for c in fuse_record(r, probs, cfg["fusion"], 50)]
                elapsed = (time.perf_counter() - start) * 1000
                predictions.append(QueryPrediction(r.query_id, ranked))
                timings.append(elapsed)
                write_line(stream, dict(query_id=r.query_id, ranking=ranked, ms=elapsed, probs=probs))
                if i % 100 == 0:
                    print(name, i + 1, len(records), round(np.mean(timings), 1), "ms", flush=True)
        info = dict(audit=audit, batch=batch, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    mean_ms=float(np.mean(timings)), metrics=evaluate_predictions(predictions, labels, precision=8))
        run_info["methods"][name] = info
        write_json(out / "run.json", run_info)
        print(name, info, flush=True)
        del adapter, verifier
        if name == "base":
            del auditor
        gc.collect()
        torch.cuda.empty_cache()
