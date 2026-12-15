"""Wait for one private run, verify the results, and rebuild local gallery indexes."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZipFile

import numpy as np

from build_external_cir import DATA, OUT, ROOT
from cir_labels_core import atomic, digest, file_hash, read_json, write_json, write_rows
from cir_s1_mining import RERANKER_REVISION, S1_REVISION
from external_cir import FLAGS
from external_mining import review_rows
from src.data.schemas import DatasetSplitGuard
from src.indexing.faiss_index import OfflineVectorIndex

TIMEOUT = 32400


def cli(*args: str, timeout: int = 120) -> str:
    result = subprocess.run(["kaggle", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if result.returncode:
        raise RuntimeError((result.stdout + "\n" + result.stderr).strip())
    return result.stdout.strip()


def log(message: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def wait(kernel_id: str, version: int, output: Path) -> None:
    ref = f"{kernel_id}/{version}"
    slug = kernel_id.split("/")[-1]
    deadline = time.monotonic() + TIMEOUT + 7200
    last = None
    while time.monotonic() < deadline:
        try:
            response = cli("kernels", "status", ref)
            state = re.search(r"KernelWorkerStatus\.(\w+)", response)
            if not state:
                raise RuntimeError(response)
            state = state[1]
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            log(f"{ref} status check unavailable: {exc}")
        else:
            if state != last:
                log(f"{ref} {state}")
                last = state
            if state == "COMPLETE":
                return
            if state not in {"QUEUED", "RUNNING"}:
                report = cli("kernels", "logs", ref)
                log_path = output / f"{slug}-v{version}.log"
                atomic(log_path, report + "\n")
                raise RuntimeError(f"{ref} ended {state}. Log saved to {log_path}")
        time.sleep(45)
    raise TimeoutError(f"Kaggle notebook did not finish before the polling deadline: {ref}")


def download(kernel_id: str, version: int, pattern: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            cli("kernels", "output", f"{kernel_id}/{version}", "-q", "-p", str(output),
                "--file-pattern", pattern, "--page-size", "200", timeout=1800)
            return
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            if attempt == 2:
                raise
            log(f"Download retry: {exc}")
            time.sleep(15)


def verify_report(report: dict, config: dict, data: dict) -> None:
    if (report["config"] != config or digest(data) != config["data_sha256"]
            or any(report.get(k) is not v for k, v in FLAGS.items())):
        raise ValueError("Run, data or eligibility flags differ")


def build_indexes(folder: Path, config: dict, data: dict) -> None:
    report = read_json(folder / "manifest.json")
    verify_report(report, config, data)
    if not report["model_audit"]["compliant"]:
        raise ValueError("Embedding audit failed")
    base = ROOT / "artifacts/cirr_train_shared_qwen_index"
    meta = read_json(base / "index_metadata.json")
    if (meta["indexing_stats"]["backbone_model"] != config["signature"]
            or meta["indexing_stats"]["backbone_is_fallback"]):
        raise ValueError("Incompatible cached CIRR vectors")
    train = set(data["pools"]["train"])
    if set(meta["image_ids"]) != train - data["images"].keys():
        raise ValueError("Cached train IDs differ")
    vectors = dict(zip(meta["image_ids"], np.load(base / "embeddings.npy", allow_pickle=False), strict=True))
    for split in ("train", "val"):
        name = split + "_gallery"
        matrix, ids_file = folder / f"{name}.npy", folder / f"{name}_ids.json"
        if any(file_hash(p) != report["files"][p.name] for p in (matrix, ids_file)):
            raise ValueError(f"Corrupt {split} download")
        ids = read_json(ids_file)
        expected = sorted({i for pool in data["pools"].values() for i in pool
                           if i in data["images"] and (i in train) == (split == "train")})
        values = np.load(matrix, allow_pickle=False)
        if (ids != expected or values.shape != (len(ids), 2048)
                or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=.01)):
            raise ValueError(f"Invalid {split} vectors")
        vectors.update(zip(ids, values, strict=True))
    paths = {i: DATA / p for i, (p, _) in data["images"].items()}
    paths.update({i: Path(p) for i, p in meta["image_paths"].items()})
    DatasetSplitGuard.assert_no_eval_overlap("augmented train", train)
    for name, ids in data["pools"].items():
        index = OfflineVectorIndex()
        if not all(paths[i].is_file() for i in ids):
            raise ValueError(f"Missing gallery files in {name}")
        index.build(ids, [str(paths[i]) for i in ids], np.stack([vectors[i] for i in ids]))
        index.indexing_stats.update(backbone_model=config["signature"], backbone_is_fallback=False,
                                    reused_embeddings=True, source_manifest_sha256=file_hash(folder / "manifest.json"))
        index.save(folder.parent / "indexes" / name)
        print(name, index.backend_used, len(ids), flush=True)


def verify_review(folder: Path, config: dict, data: dict) -> None:
    path = folder / "external-s1-review.zip"
    with ZipFile(path) as archive:
        report = json.loads(archive.read("manifest.json"))
        verify_report(report, config, data)
        if (report["s1_revision"] != S1_REVISION or report["reranker_revision"] != RERANKER_REVISION
                or report["s1_audit"]["compliant"] or report["reranker_audit"]["compliant"]):
            raise ValueError("Unexpected mining models or audits")

        def read(name: str) -> list[dict]:
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != report["files"][name]:
                raise ValueError(f"Corrupt file: {name}")
            return [json.loads(line) for line in raw.splitlines()]

        ranked = read("reranked_top20.jsonl")
        selected = read("candidates.jsonl")
        judge = read("judge_pairs.jsonl")
    relative = read_json(ROOT / "data/CIRR/image_splits/split.rc2.train.json")
    relative.update({i: p for i, (p, _) in data["images"].items()})
    pools = {name: set(ids) for name, ids in data["pools"].items()}
    checked, pairs = [], []
    for q, row in zip(data["queries"], ranked, strict=True):
        items = sorted(row["candidates"], key=lambda item: item["s1_rank"])
        pool = [{k: item[k] for k in ("image_id", "image_path", "s1_rank", "s1_score")} for item in items]
        if (any(c["image_id"] not in pools[q["pool"]] or c["image_path"] != relative[c["image_id"]]
                or not np.isfinite(c["s1_score"]) for c in pool)
                or any(a["s1_score"] < b["s1_score"] for a, b in zip(pool, pool[1:]))):
            raise ValueError(f"Invalid retrieval: {q['query_id']}")
        top, shortlist, controls = review_rows(q, pool, [item["rerank_score"] for item in items], relative)
        if row != top:
            raise ValueError(f"Reranking mismatch: {q['query_id']}")
        checked.extend(shortlist)
        pairs.extend(controls)
    if (checked != selected or pairs != judge or len({p["pair_id"] for p in judge}) != len(judge)
            or (report["query_count"], report["reranked_count"], report["selected_count"], report["judge_count"])
            != (len(ranked), len(ranked) * 20, len(ranked) * 8, len(pairs))):
        raise ValueError("Incomplete selection or judge pairs")
    for split in ("train", "val"):
        write_rows(folder / f"judge_{split}.jsonl", (p for p in judge if p["split"] == split))
    write_json(folder / "verified.json", {**report, "zip_sha256": file_hash(path)})
    print(len(ranked), "queries,", len(checked), "selected,", len(judge), "judge pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("embed", "mine"))
    parser.add_argument("version", type=int)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    config = read_json(OUT / f"{args.job}.json")
    data = read_json(OUT / "dataset/external_cir.json")
    dest = OUT / f"{args.job}-v{args.version}"
    if not args.local:
        kernel_id = read_json(OUT / args.job / "kernel-metadata.json")["id"]
        wait(kernel_id, args.version, OUT)
        pattern = r"^external_qwen/.*" if args.job == "embed" else r"^external-s1-review\.zip$"
        download(kernel_id, args.version, pattern, dest)
    if args.job == "embed":
        build_indexes(dest / "external_qwen", config, data)
    else:
        verify_review(dest, config, data)


if __name__ == "__main__":
    main()
