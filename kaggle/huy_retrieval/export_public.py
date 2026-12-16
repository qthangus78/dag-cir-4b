"""Recompute the 16 Dec CIRR public ranking from Fusion V2 and holistic scores."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import QueryPrediction
from src.models.param_auditor import PipelineComplianceAuditor
from src.pipeline.stages import Stage1Record, fuse_record
from src.submission.codabench_exporter import export_codabench_submission
from scripts.check_retrieval_export import check_export

WORK = ROOT.parent / "output"
DEST = WORK / "public_fusion_v2_holistic"
PARTS = {"pilot": "pilot16", "a": "holistic16a", "b": "holistic16b"}
PHUC = "9842e6142b0079bf7a7abf2dcb51b262d5613b8b"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    require(not git("status", "--porcelain"), "A clean checkout is required")
    files = {}

    def read(path: Path) -> bytes:
        content = path.read_bytes()
        files[str(path.relative_to(ROOT.parent))] = hashlib.sha256(content).hexdigest()
        return content

    config_path = ROOT / "configs/shared_qwen_huy_phuc.yaml"
    config = yaml.safe_load(read(config_path))
    require(not git("diff", "--name-only", PHUC, "HEAD", "--", "src/pipeline/stages.py",
                    "src/data/query_normalizer.py", "configs/shared_qwen_huy_phuc.yaml"), "Fusion code changed")
    with ZipFile(io.BytesIO(read(ROOT.parent / "cirr-public-data.zip"))) as outer:
        with ZipFile(io.BytesIO(outer.read("public-inputs.zip"))) as phase:
            queries = phase.read("queries.csv")
            inputs = list(csv.DictReader(io.StringIO(queries.decode("utf-8-sig"))))
            images = list(csv.DictReader(io.StringIO(phase.read("images.csv").decode("utf-8-sig"))))
    expected = [row["input_id"] for row in inputs]
    gallery = [row["image_id"] for row in images]
    require(len(expected) == len(set(expected)) == 4181, "Query count mismatch")
    require(len(gallery) == len(set(gallery)) == 2297, "Gallery count mismatch")
    stage = dict(np.load(io.BytesIO(read(WORK / "holistic16/fusion16.npz")), allow_pickle=False))
    ids = stage["ids"].tolist()
    require(["cirr:img:" + k for k in ids] == np.load(WORK / "qwen-val-kaggle/identifiers.npy").tolist()
            and set(gallery) == {"cirr:img:" + k for k in ids}, "Gallery mismatch")
    source = json.loads(read(WORK / "pilot16/audit.json"))
    require(source["source"] == PHUC[:7] and source["alpha"] == config["fusion"]["rerank_weight_alpha"],
            "Wrong verifier configuration")
    measurement = json.loads(read(WORK / "bge-audit-result/bge_count.json"))
    read(WORK / "bge-exact16/audit.py")
    run, = (WORK / "bge100").rglob("run.json")
    bge = json.loads(read(run))
    auditor = PipelineComplianceAuditor()
    for entry in source["components"]:
        if entry["role"] == "Cached BGE":
            require(measurement["model"] == bge["model"] and measurement["revision"] == bge["revision"]
                    and entry["model_name"] == bge["model"] + "@" + bge["revision"]
                    and entry["parameters"] == measurement["parameters"], "BGE revision or count mismatch")
            entry = {**entry, "parameters": measurement["parameters"], "counted_mode": measurement["counted_mode"]}
        require(entry["counted_mode"] == "exact_pytorch", "Missing PyTorch measurement")
        auditor.add_audited_component(entry)
    audit = auditor.verify_all()
    require(len(audit["components"]) == 6 and audit["total_parameters"] == 3964583169, "Unexpected audit")
    by_id = {row["input_id"]: row for row in inputs}
    normalizer = QueryNormalizer(**config["query_normalizer"])
    results = {}
    worker = None
    for suffix, folder in PARTS.items():
        script = read(WORK / ("cirr-v2-holistic-" + suffix) / "run.py").splitlines()[1:]
        require(worker is None or script == worker, "Different verifier implementations")
        worker = script
        part = WORK / folder
        info = json.loads(read(part / "audit.json"))
        require(info == source and info["fallback_mode"] is False, "Inconsistent audit or fallback")
        for path in sorted(part.glob("pred_*.jsonl")):
            for row in map(json.loads, read(path).splitlines()):
                i = row["i"]
                key = row["key"]
                query_id = "cirr:val:q:" + key
                require(0 <= i < len(expected) and key == stage["keys"][i] and query_id not in results,
                        "Duplicate or mismatched query")
                data = by_id[query_id]
                ref = str(stage["reference"][i])
                require(data["reference_image_id"] == "cirr:img:" + ref and not data["reference_image_id_2"]
                        and data["instruction"] == stage["texts"][i], "Public input mismatch")
                q = normalizer.normalize(data["instruction"])
                candidates = [ids[j] for j in stage["order"][i]]
                prob = np.asarray(row["p"])
                require(len(set(candidates)) == len(candidates) == len(prob) == 50 and ref not in candidates
                        and ((prob >= 0) & (prob <= 1)).all(), "Invalid candidates or probabilities")
                record = Stage1Record(key, [ref], [], q.canonical_text, list(q.removed_concepts), False,
                                      q.has_negation, q.is_swap_or_remove, candidates, [],
                                      stage["scores"][i].tolist(), stage["refs"][i].tolist())
                fused = fuse_record(record, dict(zip(candidates, row["p"])), config["fusion"], 50)
                ranked = [item.image_id for item in fused]
                require(ranked == row["fusion"], "Recomputed ranking differs from benchmark")
                results[query_id] = QueryPrediction(query_id, ["cirr:img:" + k for k in ranked])
    require(results.keys() == by_id.keys(), "Incomplete scores")
    diagnostics = dict(model_mode=dict(valid_for_submission=True, fallback_mode=False, fallback_components=[]),
                       compliance_audit=audit, run_config=dict(commit=git("rev-parse", "HEAD"), git_dirty=False,
                       config_sha256=files[str(config_path.relative_to(ROOT.parent))], source_hashes=files,
                       method="Fusion V2 + holistic, alpha 0.8, FP16 verifier, batch 10",
                       verifier_commit=PHUC, retrieval_commit=git("rev-parse", "4b52bf5")))
    paths = export_codabench_submission([results[k] for k in expected], DEST, expected)
    (DEST / "pipeline_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    (DEST / "queries.csv").write_bytes(queries)
    (DEST / "index_metadata.json").write_text(json.dumps(dict(image_ids=["cirr:img:" + k for k in ids])))
    print(check_export(Path(paths["zip"]), diagnostics, expected, gallery))


if __name__ == "__main__":
    main()
