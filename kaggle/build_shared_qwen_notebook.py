"""Bundle the integrated Huy and Phúc pipeline as a self-contained Kaggle notebook."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile

from cir_notebook import ROOT, notebook_document

DEFAULT_OUTPUT = ROOT / "artifacts/kaggle/shared-qwen-huy-phuc/shared-qwen-huy-phuc.ipynb"

INTRO = r"""
# Shared Qwen · Huy + Phúc · CIRR val

1. Import notebook này vào Kaggle, gắn CIRR (ví dụ `anhngzv/cirr-cir`) và bật Internet để tải hai revision đã ghim.
2. Chọn RTX PRO 6000 và chạy Run All. `QUERY_LIMIT = 8` chạy thử. `None` chạy cả shard. `SHARD_COUNT = 1` chạy toàn bộ CIRR val. Giảm batch nếu dùng GPU ít VRAM hơn.
3. Mở Output để lấy diagnostics, điểm hoặc ZIP. ZIP của tập con có hậu tố `DO_NOT_SUBMIT`. Để gộp nhiều shard, gắn các Notebook Output rồi điền `MERGE_DIRS` ở ô cấu hình. Lượt gộp chạy CPU.

Notebook mang theo mã pipeline. Hai nhánh dùng chung bộ mã hóa ảnh và embedding token trong một tiến trình GPU. Notebook dừng nếu audit khác **3.536.942.080** tham số hoặc phát hiện fallback. Một ảnh tham chiếu chạy verifier tổng thể. Điều kiện của các vai trò ảnh tường minh được tách và chấm tự động.
"""

SETTINGS = r"""
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/shared_qwen_huy_phuc")
CIRR_PATH = None           # Path tới thư mục chứa captions/ và image_splits/, hoặc tự tìm
QUERIES_CSV = None         # Path tới queries.csv chính thức để kiểm danh sách input_id
QUERY_LIMIT = None         # Đặt 8 để chạy thử, None để chạy toàn bộ shard
SHARD_INDEX = 0
SHARD_COUNT = 1
GALLERY_BATCH_SIZE = 32
RERANK_BATCH_SIZE = 16
PREFETCH_RERANK_BATCHES = True
GALLERY_INDEX_DIR = None   # Index shared Qwen từ lượt trước, với cùng đường dẫn ảnh CIRR
MERGE_DIRS = []            # Điền các thư mục shard có run.json và predictions.jsonl
RESUME_DIR = None          # Shard cũ cùng cấu hình, tùy chọn
"""

SETUP = r"""
import hashlib
import json
import os
from dataclasses import replace
import subprocess
import sys

if not INPUT.is_dir() or not WORK.parent.is_dir():
    raise RuntimeError("Hãy chạy notebook trong Kaggle với CIRR được gắn ở Input.")
WORK.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", "/kaggle/temp/shared_qwen_hf")

deps = ["numpy>=1.26", "PyYAML>=6", "pillow>=10.3", "psutil>=5.9.8"]
if not MERGE_DIRS:
    deps += [
        "transformers==5.24.1", "qwen-vl-utils==0.0.14",
        "accelerate>=0.34", "safetensors>=0.4.5", "faiss-cpu>=1.9,<2",
    ]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])
"""

DATA = r"""
from src.submission.config_trace import load_traced_config
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard, QueryPrediction
from src.evaluation.metrics import evaluate_predictions, format_metrics_markdown
from src.submission.codabench_exporter import (
    export_codabench_submission, read_phase_query_ids, validate_predictions,
)

def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

if CIRR_PATH is None:
    found = sorted(INPUT.rglob("cap.rc2.val.json"))
    if len(found) != 1:
        raise ValueError(f"Cần đúng một cap.rc2.val.json. Tìm thấy {found}. Hãy gắn CIRR hoặc đặt CIRR_PATH.")
    root = found[0].parent.parent
else:
    root = Path(CIRR_PATH)
DatasetSplitGuard.assert_trainable("CIRR", root)

captions = root / "captions/cap.rc2.val.json"
split_file = root / "image_splits/split.rc2.val.json"
split = read_json(split_file)
bases = (root, root / "img_raw", root.parent, root.parent / "img_raw")
image_root = next(
    (path for path in bases if all((path / rel).is_file() for rel in split.values())),
    None,
)
if image_root is None:
    raise FileNotFoundError(f"Thiếu gallery CIRR val. Ví dụ đường dẫn trong split là {next(iter(split.values()))}.")

ds = CIRRDataset(root, split="val", for_training=False)
DatasetSplitGuard.assert_no_eval_overlap("CIRR/val", (item.image_id for item in ds.corpus))
ds.corpus = [replace(item, image_path=str(image_root / split[item.image_id])) for item in ds.corpus]
gallery = {item.image_id: item.image_path for item in ds.corpus}
queries = {
    q.query_id: replace(q, reference_paths=[gallery[r] for r in q.reference_ids])
    for q in ds.queries
}
if len(queries) != len(ds.queries) or (len(queries), len(gallery)) != (4181, 2297):
    raise ValueError("CIRR val chính thức cần 4.181 query và 2.297 ảnh duy nhất.")
gallery_split_sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
data_sha = digest([hashlib.sha256(captions.read_bytes()).hexdigest(), gallery_split_sha])
all_ids = sorted(queries)
phase_ids = [f"cirr:val:q:{qid}" for qid in all_ids]
if QUERIES_CSV is not None:
    if set(read_phase_query_ids(Path(QUERIES_CSV))) != set(phase_ids):
        raise ValueError("Danh sách input_id không khớp queries.csv chính thức.")
print(f"CIRR val: {len(all_ids):,} query, {len(gallery):,} ảnh", flush=True)
"""

CHECKPOINTS = r"""
EXPECTED_PARAMETERS = 3_536_942_080

def checked_manifest(folder):
    manifest = read_json(folder / "run.json")
    method = manifest["method"]
    expected_source = method["source_sha256"] == SOURCE_SHA and method["data_sha256"] == data_sha
    audit = manifest["audit"]
    if (
        not expected_source or digest(method) != manifest["method_sha256"]
        or audit["total_parameters"] != EXPECTED_PARAMETERS or not audit["compliant"]
        or len(audit["components"]) != 4 or any(c["counted_mode"] != "exact_pytorch" for c in audit["components"])
        or manifest["fallback_mode"]
    ):
        raise ValueError(f"Run không khớp mã, dữ liệu hoặc audit: {folder}")
    return manifest

def read_predictions(folder, expected):
    path = folder / "predictions.jsonl"
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        qid = row["query_id"]
        ids = row["image_ids"]
        if (
            not isinstance(ids, list) or len(ids) != 50
            or len(set(ids)) != len(ids) or qid in rows or qid not in expected
            or set(ids) - gallery.keys() or set(ids) & set(queries[qid].reference_ids)
        ):
            raise ValueError(f"Dự đoán lỗi hoặc trùng query {qid}: {path}")
        rows[qid] = QueryPrediction(query_id=qid, ranked_image_ids=ids)
    return rows
"""

RUN = r"""
if not MERGE_DIRS:
    import torch
    import transformers
    from src.pipeline.cir_pipeline import AutonomousCIRPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU trong Kaggle Settings rồi chạy lại.")
    if not 0 <= SHARD_INDEX < SHARD_COUNT <= len(all_ids):
        raise ValueError("Cần 0 <= SHARD_INDEX < SHARD_COUNT <= số query.")
    if QUERY_LIMIT is not None and QUERY_LIMIT < 1:
        raise ValueError("QUERY_LIMIT cần là số nguyên dương hoặc None.")
    if GALLERY_BATCH_SIZE < 1 or RERANK_BATCH_SIZE < 1:
        raise ValueError("GALLERY_BATCH_SIZE và RERANK_BATCH_SIZE cần là số nguyên dương.")

    dtype = "bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16"
    print(f"GPU: {torch.cuda.get_device_name(0)}, dtype: {dtype}", flush=True)
    cfg, trace = load_traced_config("configs/shared_qwen_huy_phuc.yaml", root=CODE)
    cfg["retriever"]["dtype"] = cfg["reranker"]["dtype"] = dtype
    cfg["index"]["batch_size"] = GALLERY_BATCH_SIZE
    cfg["reranker"]["batch_size"] = RERANK_BATCH_SIZE
    cfg["reranker"]["prefetch_batches"] = PREFETCH_RERANK_BATCHES

    pipeline = AutonomousCIRPipeline(cfg, allow_local_fallback=False)
    audit = pipeline.auditor.to_dict()
    if pipeline.fallback_components or audit["total_parameters"] != EXPECTED_PARAMETERS:
        raise RuntimeError("Pipeline không đạt audit trọng số dùng chung.")
    print(pipeline.auditor.to_markdown_table(), flush=True)

    index_key = digest([
        gallery_split_sha, str(image_root.resolve()), pipeline.backbone_signature,
        cfg["index"]["backend"], cfg["index"]["index_type"], str(torch.__version__), transformers.__version__,
    ])
    index_dir = Path(GALLERY_INDEX_DIR) if GALLERY_INDEX_DIR is not None else WORK / f"index_{index_key[:12]}"
    reused_index = (index_dir / "index_metadata.json").is_file()
    if reused_index or GALLERY_INDEX_DIR is not None:
        offline = pipeline.load_gallery_index(index_dir, corpus=ds.corpus)
    else:
        offline = pipeline.build_gallery_index(ds.corpus, save_dir=index_dir)
    print(f"Index {'loaded' if reused_index else 'built'}: {index_dir} · {offline}", flush=True)
    index_sha = {"image_ids": digest(pipeline.index.image_ids)}
    index_sha.update({
        name: hashlib.sha256((index_dir / name).read_bytes()).hexdigest()
        for name in ("embeddings.npy", "gallery.faiss")
        if (index_dir / name).is_file()
    })
    method = {
        **trace,
        "data_sha256": data_sha,
        "index_sha256": index_sha,
        "source_sha256": SOURCE_SHA,
        "config": cfg,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    method_sha = digest(method)
    selected = all_ids[SHARD_INDEX::SHARD_COUNT][:QUERY_LIMIT]
    if not selected:
        raise ValueError("Shard rỗng.")
    wanted = set(selected)
    run_name = f"{method_sha[:12]}_shard{SHARD_INDEX:02d}-of-{SHARD_COUNT:02d}"
    if QUERY_LIMIT is not None:
        run_name += f"_limit{QUERY_LIMIT}"
    run_dir = WORK / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "method": method,
        "method_sha256": method_sha,
        "selected_sha256": digest(selected),
        "query_limit": QUERY_LIMIT,
        "fallback_mode": False,
        "audit": audit,
        "shard": [SHARD_INDEX, SHARD_COUNT],
    }
    expected_manifest = run_dir / "run.json"
    if expected_manifest.exists() and checked_manifest(run_dir) != manifest:
        raise ValueError("Đầu ra cũ khác manifest. Chọn shard mới hoặc đổi tên thư mục cũ.")
    write_json(expected_manifest, manifest)

    results = read_predictions(run_dir, wanted)
    ledger = run_dir / "predictions.jsonl"
    with ledger.open("a", encoding="utf-8") as output:
        if RESUME_DIR is not None:
            previous_dir = Path(RESUME_DIR)
            if checked_manifest(previous_dir) != manifest:
                raise ValueError("RESUME_DIR phải là cùng shard, query và cấu hình.")
            for qid, pred in read_predictions(previous_dir, wanted).items():
                if qid in results:
                    if results[qid].ranked_image_ids != pred.ranked_image_ids:
                        raise ValueError(f"Hai checkpoint bất đồng ở {qid}.")
                    continue
                output.write(json.dumps({"query_id": qid, "image_ids": pred.ranked_image_ids}) + "\n")
                results[qid] = pred
            output.flush()

        pipeline.profiler.start_session()
        for number, qid in enumerate(selected, 1):
            if qid in results:
                continue
            prediction = pipeline.retrieve_one(queries[qid], top_k=50)
            validate_predictions([prediction], [qid], min_k=50)
            results[qid] = prediction
            output.write(json.dumps({"query_id": qid, "image_ids": prediction.ranked_image_ids}) + "\n")
            output.flush()
            pipeline.profiler.record_query(prediction.latency_ms, prediction.reranked_count)
            if number == 1 or number % 25 == 0 or number == len(selected):
                print(f"{number}/{len(selected)} queries · {prediction.latency_ms / 1000:.2f}s · {prediction.gate_reason}", flush=True)
        performance = pipeline.profiler.end_session()
    if results.keys() != wanted:
        raise RuntimeError("Shard chưa đủ query.")
    diagnostics = {
        "compliance_audit": audit, "offline_indexing_cost": offline,
        "gallery_index_reused": reused_index,
        "runtime_performance_this_session": performance, "run_manifest": manifest,
    }
else:
    manifests = [checked_manifest(Path(folder)) for folder in MERGE_DIRS]
    if len({m["method_sha256"] for m in manifests}) != 1:
        raise ValueError("Các shard phải cùng method, dtype, revision và dữ liệu.")
    results = {}
    for folder, manifest in zip(map(Path, MERGE_DIRS), manifests, strict=True):
        shard_index, shard_count = manifest["shard"]
        if not 0 <= shard_index < shard_count <= len(all_ids):
            raise ValueError(f"Thông tin shard không hợp lệ: {folder}.")
        expected_shard = all_ids[shard_index::shard_count][:manifest["query_limit"]]
        if digest(expected_shard) != manifest["selected_sha256"]:
            raise ValueError(f"Danh sách query không khớp manifest: {folder}.")
        rows = read_predictions(folder, set(expected_shard))
        if rows.keys() != set(expected_shard):
            raise ValueError(f"Shard còn thiếu query: {folder}. Chạy tiếp trước khi gộp.")
        if results.keys() & rows.keys():
            raise ValueError(f"Có query trùng khi gộp {folder}.")
        results.update(rows)
    method_id = manifests[0]["method_sha256"][:12]
    selection_id = digest(sorted(results))[:12]
    run_dir = WORK / f"merged_{method_id}_{selection_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = {"compliance_audit": manifests[0]["audit"], "run_manifest": manifests[0]}
"""

EXPORT = r"""
predictions = [results[qid] for qid in all_ids if qid in results]
expected = [qid for qid in all_ids if qid in results]
validate_predictions(predictions, expected, min_k=50)
metrics = evaluate_predictions(predictions, {qid: ds.qrels[qid] for qid in expected})
print(format_metrics_markdown(metrics))

mapped = [
    QueryPrediction(
        query_id=f"cirr:val:q:{pred.query_id}",
        ranked_image_ids=[f"cirr:img:{image_id}" for image_id in pred.ranked_image_ids],
    )
    for pred in predictions
]
complete = len(predictions) == len(all_ids)
expected_phase_ids = phase_ids if complete else [f"cirr:val:q:{qid}" for qid in expected]
provenance = diagnostics["run_manifest"]["method"]
diagnostics["run_config"] = {key: provenance[key] for key in ("config_path", "config_sha256", "config_yaml")}
diagnostics["export_git"] = {"git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY}
reason = "SUBSET" if not complete else None
validate_predictions(mapped, expected_phase_ids, min_k=50)
files = export_codabench_submission(
    mapped, run_dir, expected_query_ids=expected_phase_ids,
    do_not_submit=reason,
)
diagnostics.update({
    "model_mode": {"fallback_mode": False, "valid_for_submission": reason is None},
    "do_not_submit_reason": reason,
    "dataset_type": "cirr", "split": "val",
    "query_count": len(predictions), "gallery_count": len(gallery),
    "official_query_csv_checked": QUERIES_CSV is not None,
    "evaluation_metrics": metrics,
})
write_json(run_dir / "pipeline_diagnostics.json", diagnostics)
print(f"Output: {files['zip']}", flush=True)
"""


def source_bundle(extra_paths: tuple[Path, ...] = (), *, embedded: dict[Path, bytes] | None = None) -> tuple[str, str]:
    folders = ("data", "evaluation", "indexing", "models", "pipeline", "submission")
    paths = [
        ROOT / "src/__init__.py", ROOT / "configs/shared_qwen_huy_phuc.yaml",
        ROOT / "kaggle/cir_notebook.py", Path(__file__).resolve(),
    ]
    paths.extend(path for folder in folders for path in (ROOT / "src" / folder).rglob("*.py"))
    paths.extend(extra_paths)
    embedded = embedded or {}
    paths.extend(embedded)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(set(paths)):  # a config passed again as an extra path is stored once
            entry = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            entry.compress_type = zipfile.ZIP_DEFLATED
            data = embedded[path] if path in embedded else path.read_bytes()
            bundle.writestr(entry, data.replace(b"\r\n", b"\n"))
    payload = buffer.getvalue()
    return base64.b64encode(payload).decode("ascii"), sha256(payload).hexdigest()


def git_provenance() -> tuple[str | None, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None, True
    return commit, bool(status.strip())


def bootstrap(payload: str, fingerprint: str) -> str:
    commit, dirty = git_provenance()
    return f"""import base64
from io import BytesIO
import zipfile

SOURCE_SHA = {fingerprint!r}
GIT_COMMIT = {commit!r}
GIT_DIRTY = {dirty!r}
archive = base64.b64decode({payload!r}, validate=True)
if hashlib.sha256(archive).hexdigest() != SOURCE_SHA:
    raise ValueError("Mã pipeline nhúng trong notebook bị thay đổi.")
CODE = WORK / "code" / SOURCE_SHA[:12]
CODE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BytesIO(archive)) as bundle:
    bundle.extractall(CODE)
sys.path.insert(0, str(CODE))
print(f"Source SHA-256: {{SOURCE_SHA}}", flush=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload, fingerprint = source_bundle()
    cells = [
        ("markdown", "instructions", INTRO),
        ("code", "settings", SETTINGS),
        ("code", "dependencies", SETUP),
        ("code", "pipeline-source", bootstrap(payload, fingerprint)),
        ("code", "cirr-val", DATA),
        ("code", "checkpoints", CHECKPOINTS),
        ("code", "run-or-merge", RUN),
        ("code", "results", EXPORT),
    ]
    for kind, name, source in cells:
        if kind == "code":
            compile(source, f"<notebook {name}>", "exec")
    notebook = notebook_document(cells)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
