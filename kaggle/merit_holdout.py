"""Run the three frozen BCE adapters on the original 80-query MERIT holdout."""

from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
import yaml

from src.data.schemas import CIRQuery, CorpusItem, DatasetSplitGuard, QueryPrediction, RelevanceJudgment
from src.evaluation.condition_replay import compare
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.stages import fuse_record
from src.training.merit_lora import build_verifier


def run(inputs: Path, out: Path, metadata: dict[str, Any], clean: bool) -> None:
    out.mkdir(exist_ok=True, parents=True)
    blob, = inputs.rglob("merit_holdout.bin")
    if sha256(blob.read_bytes()).hexdigest() != metadata["holdout_sha256"]:
        raise ValueError("Holdout digest mismatch")
    data = Path("/kaggle/temp/merit_eval")
    with ZipFile(blob) as z:
        z.extractall(data)
    images = json.loads((data / "test_images.json").read_text(encoding="utf-8"))
    gallery = json.loads((data / "test_gallery.json").read_text(encoding="utf-8"))
    rows = json.loads((data / "test_queries.json").read_text(encoding="utf-8"))
    DatasetSplitGuard.register_eval_only(data, list(images) + ["merit:" + k for k in images])
    if len(rows) != 80 or len(set(gallery)) != 284:
        raise ValueError("Unexpected MERIT split")
    if clean:
        excluded = set(metadata["overlap_ids"])
        rows = [r for r in rows if not excluded.intersection(
            r["reference_ids"] + r["positive_ids"] + r["hard_negative_ids"])]
        gallery = [k for k in gallery if k not in excluded]
    metadata.update(queries=len(rows), gallery=len(gallery), clean=clean)
    corpus = [CorpusItem(k, str(data / images[k]["path"])) for k in gallery]
    queries, labels = [], {}
    for row in rows:
        qid = row["query_id"]
        refs = [images[k]["canonical_id"] for k in row["reference_ids"]]
        text = row["caption"].replace("<image>", "").strip()
        queries.append(CIRQuery(qid, refs, [str(data / images[k]["path"]) for k in refs], text))
        labels[qid] = RelevanceJudgment(qid, set(row["gallery_positive_ids"]),
                                        set(row["gallery_hard_negative_ids"]) - set(refs))
    if len(labels) != (78 if clean else 80) or len(set(gallery)) != (283 if clean else 284):
        raise ValueError("Unexpected MERIT split")
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf-8"))
    pipeline = AutonomousCIRPipeline(cfg, allow_local_fallback=False, load_reranker=False)
    if pipeline.fallback_components:
        raise ValueError("Fallback is forbidden")
    torch.cuda.reset_peak_memory_stats()
    index = pipeline.build_gallery_index(corpus)
    index["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    start = time.perf_counter()
    records = [pipeline.run_stage1(q, top_k=50) for q in queries]
    metadata.update(index=index, stage1_seconds=time.perf_counter()-start,
                    gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                    stage1_audit=pipeline.auditor.to_dict(), methods={}, valid_for_submission=False,
                    fallback_mode=False)
    if any(len(set(r.candidate_ids)) != 50 or set(r.reference_ids) & set(r.candidate_ids) for r in records):
        raise ValueError("Invalid Stage 1 pool")
    (out / "stage1.jsonl").write_text("".join(r.to_json()+"\n" for r in records))
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    predictions = {"stage1": [QueryPrediction(r.query_id, r.candidate_ids) for r in records]}
    for name, hashes in metadata["adapters"].items():
        run_file, = inputs.rglob(f"{name}/run.json")
        adapter_path = run_file.parent / "adapter"
        for file, digest in hashes.items():
            if sha256((adapter_path / file).read_bytes()).hexdigest() != digest:
                raise ValueError("Adapter mismatch")
        verifier, adapter, audit = build_verifier(cfg["reranker"], {}, adapter_path)
        adapter.eval()
        if verifier.using_fallback or audit["total_parameters"] != 3538547712:
            raise ValueError("Unexpected parameter count or fallback")
        verifier.batch_size = 25
        verifier.prefetch_batches = True
        torch.cuda.reset_peak_memory_stats()
        timings = []
        predictions[name] = []
        predictions[name + "_raw"] = []
        with (out / f"{name}.jsonl").open("w") as stream:
            for r in records:
                start = time.perf_counter()
                scores = verifier.score_candidates(r.reference_paths, r.canonical_text, r.candidate_paths)
                probs = dict(zip(r.candidate_ids, scores.tolist(), strict=True))
                if not all(0 <= x <= 1 for x in probs.values()):
                    raise ValueError("Invalid probability")
                ids = [c.image_id for c in fuse_record(r, probs, cfg["fusion"], 50)]
                timings.append((time.perf_counter() - start)*1000)
                predictions[name].append(QueryPrediction(r.query_id, ids))
                predictions[name + "_raw"].append(QueryPrediction(
                    r.query_id, sorted(probs, key=probs.get, reverse=True)))
                stream.write(json.dumps(dict(query_id=r.query_id, ranking=ids, probs=probs, ms=timings[-1]))+"\n")
        metadata["methods"][name] = dict(audit=audit, mean_ms=float(np.mean(timings)),
                                         p95_ms=float(np.percentile(timings, 95)),
                                         peak_gib=torch.cuda.max_memory_allocated()/2**30)
        print(name, metadata["methods"][name], flush=True)
        del verifier, adapter
        gc.collect()
        torch.cuda.empty_cache()
    report = compare(predictions, labels, {"all": set(labels)}, baseline="bce_mix_0")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    for subset in ("clean", "full"):
        run(Path("/kaggle/input"), Path("/kaggle/working/holdout") / subset,
            json.loads(sys.argv[1]), clean=subset == "clean")
