"""Compare stock Qwen with frozen RTX BCE-20 predictions on identical MERIT candidates."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Any
from zipfile import ZipFile

SLUG = "cs419-merit-qwen-vs-bce20"
FILES = ("run.json", "stage1.jsonl", "bce_mix_20.jsonl")


def build() -> None:
    from build_merit_holdout import (ACCELERATOR, COMPETITION, DATA_SLUG, DOCKER_IMAGE, OWNER, ROOT,
                                    SETUP, SLUG as PREVIOUS, WORKDIR, bootstrap, source_bundle, write_notebook)

    pool = WORKDIR / "results/v1/holdout/clean"
    digests = {name: sha256((pool / name).read_bytes()).hexdigest() for name in FILES}
    payload, digest = source_bundle((Path(__file__).resolve(),))
    run = f"params = dict(digests={digests!r}, commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA)\n"
    run += """os.environ['PYTHONPATH'] = os.pathsep.join([str(CODE), str(libs), os.environ.get('PYTHONPATH', '')])
subprocess.run([sys.executable, '-u', str(CODE / 'kaggle/merit_qwen_compare.py'), json.dumps(params)], check=True)
"""
    write_notebook(WORKDIR / SLUG, OWNER, SLUG, "CS419 MERIT Qwen vs BCE20", [
        ("code", "setup", SETUP), ("code", "source", bootstrap(payload, digest)), ("code", "run", run),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
        competition_sources=[COMPETITION], dataset_sources=[f"{OWNER}/{DATA_SLUG}"],
        kernel_sources=[f"{OWNER}/cs419-shared-qwen-inputs", f"{OWNER}/cs419-merit-offline-inputs",
                        f"{OWNER}/{PREVIOUS}"])
    print(digest)


def evaluate(meta: dict[str, Any]) -> None:
    import numpy as np
    import torch
    import yaml
    from src.data.schemas import DatasetSplitGuard, QueryPrediction, RelevanceJudgment
    from src.evaluation.condition_replay import compare
    from src.models.param_auditor import PipelineComplianceAuditor
    from src.models.reranker import CrossModalReranker
    from src.models.shared_qwen import EMBEDDING_PARAMETERS, SHARED_TOKEN_PARAMETERS, SHARED_VISION_PARAMETERS
    from src.pipeline.stages import Stage1Record, fuse_record

    inputs = Path("/kaggle/input")
    out = Path("/kaggle/working/compare")
    out.mkdir(exist_ok=True)
    pool, = inputs.rglob("holdout/clean/stage1.jsonl")
    for name in FILES:
        if sha256((pool.parent / name).read_bytes()).hexdigest() != meta["digests"][name]:
            raise ValueError(name)
    prior = json.loads((pool.parent / "run.json").read_text())
    blob, = inputs.rglob("merit_holdout.bin")
    if (not prior["clean"] or prior["fallback_mode"] or prior["queries"] != 78
            or sha256(blob.read_bytes()).hexdigest() != prior["holdout_sha256"]):
        raise ValueError("Unexpected prior run")
    data = Path("/kaggle/temp/merit_eval")
    with ZipFile(blob) as archive:
        archive.extractall(data)
    images = json.loads((data / "test_images.json").read_text())
    DatasetSplitGuard.register_eval_only(data, list(images) + ["merit:" + k for k in images])
    excluded = set(prior["overlap_ids"])
    gallery = set(json.loads((data / "test_gallery.json").read_text())) - excluded
    labels = {}
    for row in json.loads((data / "test_queries.json").read_text()):
        if excluded.intersection(row["reference_ids"] + row["positive_ids"] + row["hard_negative_ids"]):
            continue
        q = row["query_id"]
        refs = {images[k]["canonical_id"] for k in row["reference_ids"]}
        labels[q] = RelevanceJudgment(q, set(row["gallery_positive_ids"]), set(row["gallery_hard_negative_ids"]) - refs)
    records = [Stage1Record.from_json(line) for line in pool.read_text().splitlines()]
    bce = list(map(json.loads, (pool.parent / "bce_mix_20.jsonl").read_text().splitlines()))
    if len(records) != 78 or len(labels) != 78 or {r.query_id for r in records} != labels.keys():
        raise ValueError("Holdout mismatch")
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/shared_qwen_huy_phuc.yaml").read_text())
    rc = cfg["reranker"]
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
    if verifier.using_fallback or audit["total_parameters"] != 3536942080:
        raise ValueError("Unexpected verifier")
    verifier.batch_size = 25
    verifier.prefetch_batches = True
    torch.cuda.reset_peak_memory_stats()
    rankings = {"base": [], "bce_mix_20": []}
    timings = []
    with (out / "base.jsonl").open("w") as stream:
        for r, saved in zip(records, bce, strict=True):
            ids = set(r.candidate_ids)
            if (len(ids) != 50 or not ids <= gallery - set(r.reference_ids)
                    or saved["query_id"] != r.query_id or ids != saved["probs"].keys()):
                raise ValueError("Candidate mismatch")
            ranked = [c.image_id for c in fuse_record(r, saved["probs"], cfg["fusion"], 50)]
            if ranked != saved["ranking"]:
                raise ValueError("BCE replay mismatch")
            rankings["bce_mix_20"].append(QueryPrediction(r.query_id, ranked))
            start = time.perf_counter()
            scores = verifier.score_candidates(r.reference_paths, r.canonical_text, r.candidate_paths)
            probs = dict(zip(r.candidate_ids, scores.tolist(), strict=True))
            if not all(0 <= p <= 1 for p in probs.values()):
                raise ValueError("Invalid probability")
            ranked = [c.image_id for c in fuse_record(r, probs, cfg["fusion"], 50)]
            timings.append((time.perf_counter() - start) * 1000)
            rankings["base"].append(QueryPrediction(r.query_id, ranked))
            stream.write(json.dumps(dict(query_id=r.query_id, ranking=ranked, probs=probs, ms=timings[-1]))+"\n")
    report = compare(rankings, labels, {"clean": set(labels)}, baseline="base")
    meta.update(audit=audit, gpu=torch.cuda.get_device_name(), fallback_mode=False, valid_for_submission=False,
                mean_ms=float(np.mean(timings)), p95_ms=float(np.percentile(timings, 95)),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        build()
    else:
        evaluate(json.loads(sys.argv[1]))
