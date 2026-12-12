"""Start reranking after S1 on Kaggle, then verify and save the review ZIP locally."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
from io import TextIOWrapper
import json
import os
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZipFile

from build_cir_s1_mining_notebooks import ACCELERATOR, INPUT_SLUGS, OWNER, RERANK_SLUG, ROOT, S1_SLUG
from cir_labels_core import atomic, read_json, write_json
from cir_s1_mining import DEPTH, QUERY_COUNT, RERANKER_MODEL, RERANKER_REVISION, RERANK_SLOTS, S1_LIMIT, S1_SLOTS, score_pool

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


def wait(slug: str, version: int, output: Path) -> None:
    ref = f"{OWNER}/{slug}/{version}"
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


def push(bundle: Path, receipt: Path) -> int:
    if receipt.is_file():
        return int(read_json(receipt)["version"])
    response = cli("kernels", "push", "-p", str(bundle), "--accelerator", ACCELERATOR, "--timeout", str(TIMEOUT))
    log(response)
    version = re.search(r"Kernel version (\d+) successfully pushed", response)
    if not version:
        raise RuntimeError("Kaggle did not return a notebook version")
    write_json(receipt, {"version": int(version[1]), "response": response})
    return int(version[1])


def download(slug: str, version: int, pattern: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            cli("kernels", "output", f"{OWNER}/{slug}/{version}", "-q", "-p", str(output),
                "--file-pattern", pattern, "--page-size", "200", timeout=1800)
            return
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            if attempt == 2:
                raise
            log(f"Download retry: {exc}")
            time.sleep(15)


def verify_zip(path: Path, s1: dict) -> dict:
    with ZipFile(path) as archive:
        with archive.open("manifest.json") as stream:
            report = json.load(stream)
        if report["s1"] != s1 or report["valid_for_submission"] or report["train_eligible"]:
            raise ValueError("Review ZIP has unexpected S1 provenance or eligibility")
        components = report["reranker_audit"]["components"]
        if (report["reranker_revision"] != RERANKER_REVISION or len(components) != 1
                or components[0]["model_name"] != RERANKER_MODEL or components[0]["counted_mode"] != "exact_pytorch"):
            raise ValueError("Review ZIP does not contain scores from the pinned reranker")
        tables = {}
        for name in ("queries", "reranked_top20", "candidates"):
            with archive.open(f"{name}.jsonl") as stream:
                tables[name] = [json.loads(line) for line in stream]
        with archive.open("candidates.csv") as stream:
            csv_rows = list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8", newline="")))
        json_as_csv = [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)
                        for key, value in row.items()} for row in tables["candidates"]]
    expected = {"queries": QUERY_COUNT, "reranked_top20": QUERY_COUNT, "candidates": QUERY_COUNT * (RERANK_SLOTS + S1_SLOTS)}
    if {name: len(table) for name, table in tables.items()} != expected or csv_rows != json_as_csv:
        raise ValueError("Review ZIP has mismatched row counts or CSV/JSONL contents")
    if len({row["base_query_id"] for row in tables["queries"]}) != QUERY_COUNT:
        raise ValueError("Review ZIP contains duplicate queries")

    slots = RERANK_SLOTS + S1_SLOTS
    branches: Counter[str] = Counter()
    anchors = 0
    for offset, (query, pool) in enumerate(zip(tables["queries"], tables["reranked_top20"], strict=True)):
        candidates = pool.pop("candidates")
        if pool != query or query["source"] != "cirr" or query["split"] != "train":
            raise ValueError("Review ZIP contains an unexpected query or split")
        ordered = sorted(candidates, key=lambda item: item["s1_rank"])
        ranked, selected = score_pool(ordered, [item["rerank_score"] for item in ordered])
        expected_selection = [{**query, **item, "train_eligible": False} for item in selected]
        if (ranked != candidates or expected_selection != tables["candidates"][offset * slots:(offset + 1) * slots]
                or any(item["image_id"] in query["reference_ids"]
                       or item["is_official_anchor"] != (item["image_id"] == query["anchor_positive"])
                       for item in ranked)):
            raise ValueError(f"Incorrect shortlist for {query['base_query_id']}")
        branches.update(row["selection_branch"] for row in selected)
        anchors += sum(row["is_official_anchor"] for row in selected)
    if (report["query_count"], report["reranked_count"], report["selected_count"], report["s1_selection_depth"]) != (
        QUERY_COUNT, QUERY_COUNT * DEPTH, expected["candidates"], S1_LIMIT
    ):
        raise ValueError("Review manifest counts do not match the verified tables")
    return {"queries": QUERY_COUNT, "reranked_pairs": QUERY_COUNT * DEPTH,
            "selected_pairs": expected["candidates"], "by_branch": dict(branches), "selected_official_anchors": anchors}


def record_result(path: Path, heading: str, result: str) -> None:
    if path.exists():
        text = path.read_text(encoding="utf-8")
        marker = f"<!-- {heading} -->"
        before, separator, tail = text.partition(marker)
        if separator and marker in tail:
            _, _, after = tail.partition(marker)
            atomic(path, f"{before}{marker}\n{result}\n{marker}{after}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    s1_source = parser.add_mutually_exclusive_group(required=True)
    s1_source.add_argument("--s1-version", type=int, help="Already launched S1 notebook version")
    s1_source.add_argument("--inputs-s1-version", type=int, help="Wait for the staged weights, then launch S1")
    parser.add_argument("--inputs-rerank-version", type=int, help="Wait for the staged reranker before launching it")
    parser.add_argument("--experiment-log", type=Path)
    args = parser.parse_args()
    bundle = args.bundle_dir.resolve()
    local = bundle / "download"
    s1_version = args.s1_version
    if s1_version is None:
        wait(INPUT_SLUGS["s1"], args.inputs_s1_version, local)
        s1_version = push(bundle / "s1", bundle / f"s1-after-inputs-v{args.inputs_s1_version}.json")
    wait(S1_SLUG, s1_version, local)
    download(S1_SLUG, s1_version, r"^cirr_s1/manifest\.json$", local)
    s1 = read_json(local / "cirr_s1/manifest.json")
    if (s1["query_count"] != QUERY_COUNT or s1["depth"] != DEPTH or s1["valid_for_submission"]
            or s1["train_eligible"] or s1["indexing"]["backend"] != "faiss_FlatIP"
            or "RTX PRO 6000" not in s1["gpu"].upper()):
        raise ValueError("S1 manifest is incomplete or unexpected")
    if args.inputs_rerank_version:
        wait(INPUT_SLUGS["rerank"], args.inputs_rerank_version, local)
    version = push(bundle / "rerank", bundle / f"rerank-after-s1-v{s1_version}.json")
    if args.experiment_log:
        record_result(args.experiment_log, "s1-result", (
            f"- S1 v{s1_version} hoàn tất 1.200 query và {s1['indexing']['num_gallery_images']:,} ảnh gallery. "
            f"Đếm {s1['model_audit']['total_parameters']:,} tham số trên {s1['gpu']}. "
            f"Nạp model {s1['model_load_sec']:.1f} giây, encode query {s1['query_encoding_sec']:.1f} giây, "
            f"indexing offline {s1['indexing']['total_offline_indexing_sec']:.1f} giây và tìm top 20 {s1['search_sec']:.1f} giây. "
            f"VRAM cấp phát đỉnh {s1['peak_allocated_bytes'] / 1024 ** 3:.2f} GiB.\n"
            f"- Đã khởi chạy rerank v{version}. [Kaggle](https://www.kaggle.com/code/{OWNER}/{RERANK_SLUG})"
        ))
    wait(RERANK_SLUG, version, local)
    download(RERANK_SLUG, version, r"^cirr-s1-mining-review\.zip$", local)
    archive = local / "cirr-s1-mining-review.zip"
    report = verify_zip(archive, s1)
    write_json(local / "verified.json", report)
    if args.experiment_log:
        with ZipFile(archive) as exported:
            rerank = json.loads(exported.read("manifest.json"))
        record_result(args.experiment_log, "rerank-result", (
            f"- Rerank v{version} chấm {report['reranked_pairs']:,} cặp trong {rerank['rerank_sec']:.1f} giây. "
            f"Nạp model {rerank['model_load_sec']:.1f} giây. Đếm {rerank['reranker_audit']['total_parameters']:,} tham số. "
            f"VRAM cấp phát đỉnh {rerank['peak_allocated_bytes'] / 1024 ** 3:.2f} GiB.\n"
            f"- Đã tải và kiểm tra {report['selected_pairs']:,} dòng cho {report['queries']:,} query. "
            f"Chọn {report['by_branch']['reranker']:,} ảnh theo Qwen và {report['by_branch']['s1_top10']:,} ảnh theo S1, "
            f"trong đó có {report['selected_official_anchors']:,} lượt xuất hiện của anchor chính thức. "
            f"[Output Kaggle](https://www.kaggle.com/code/{OWNER}/{RERANK_SLUG}/output)"
        ))
    log(f"Verified {archive}: {report}")


if __name__ == "__main__":
    main()
