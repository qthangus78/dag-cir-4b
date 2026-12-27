"""Mine a frozen CIRR cohort with BGE-VL-MLLM-S1 and the CIR reranker."""
from __future__ import annotations

import csv
from io import StringIO
import json
import math
from pathlib import Path
import time
from typing import Any, TYPE_CHECKING, Iterator, Literal
from zipfile import ZIP_DEFLATED, ZipFile

from cir_labels_core import atomic, digest, file_hash, read_json, rows, write_json, write_rows

if TYPE_CHECKING:
    from cir_s1_dataset import KaggleCIRRDataset

S1_MODEL = "BAAI/BGE-VL-MLLM-S1"
S1_REVISION = "455ac20c111813fbb263dd0f22d47d173a971582"
RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-8B"
RERANKER_REVISION = "b212dc8c91a8164aef1ea2de9c1a867611e75c04"
RERANKER_DECLARED_PARAMS = 8_000_000_000
S1_PROMPT = (
    "Retrieve the target image that best meets the combined criteria by using both the "
    "provided image and the image retrieval instructions: "
)
QUERY_COUNT = 1200
DEPTH = 20
S1_LIMIT = 10
RERANK_SLOTS = 6
S1_SLOTS = 2
PRECISION = "bfloat16"
STATUS = {"purpose": "cirr_train_candidate_review", "train_eligible": False, "valid_for_submission": False}


def frozen_ids(snapshot: Path, dataset) -> list[str]:
    selected = [row for row in rows(snapshot) if (row["source"], row["split"]) == ("cirr", "train")]
    official = {query.query_id: query for query in dataset.queries}
    ids = [row["original_query_id"] for row in selected]
    if len(ids) != QUERY_COUNT or len(set(ids)) != QUERY_COUNT:
        raise ValueError(f"Frozen snapshot must contain exactly {QUERY_COUNT} distinct CIRR train queries")
    for row, query_id in zip(selected, ids, strict=True):
        query = official[query_id]
        if (row["base_query_id"], row["reference_ids"], row["modification_text"], row["anchor_positive"]) != (
            f"cirr:train:{query_id}", query.reference_ids, query.modification_text, dataset.target_hard[query_id]
        ):
            raise ValueError(f"Frozen query differs from official CIRR train metadata: {query_id}")
    return ids


def load_cirr(root: Path, split: Literal["train", "val"]) -> tuple[KaggleCIRRDataset, dict[str, str], str]:
    from cir_s1_dataset import KaggleCIRRDataset

    captions = root / f"captions/cap.rc2.{split}.json"
    splits = root / f"image_splits/split.rc2.{split}.json"
    # The loader validates trainability and the evaluation-only image registry.
    dataset = KaggleCIRRDataset(root, split)
    split_paths = read_json(splits)
    return dataset, split_paths, digest([file_hash(captions), file_hash(splits)])


def load_train(root: Path) -> tuple[KaggleCIRRDataset, dict[str, str], str]:
    return load_cirr(root, "train")


def score_pool(pool: list[dict], scores: list[float]) -> tuple[list[dict], list[dict]]:
    if (len(pool) != DEPTH or len(scores) != DEPTH
            or len({item["image_id"] for item in pool}) != DEPTH
            or [item["s1_rank"] for item in pool] != list(range(1, DEPTH + 1))):
        raise ValueError("Reranking requires 20 distinct candidates in S1 order")
    if not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
        raise ValueError("Reranker produced an invalid probability")
    ranked = [{**item, "rerank_score": float(score)} for item, score in zip(pool, scores, strict=True)]
    ranked.sort(key=lambda item: (-item["rerank_score"], item["s1_rank"]))
    for rank, item in enumerate(ranked, 1):
        item["rerank_rank"] = rank

    leading = ranked[:RERANK_SLOTS]
    remaining_top10 = sorted(
        (item for item in ranked[RERANK_SLOTS:] if item["s1_rank"] <= S1_LIMIT),
        key=lambda item: item["s1_rank"],
    )
    selected = ([{**item, "selection_branch": "reranker"} for item in leading]
                + [{**item, "selection_branch": "s1_top10"} for item in remaining_top10[:S1_SLOTS]])
    for slot, item in enumerate(selected, 1):
        item["selection_slot"] = slot
    return ranked, selected


def model_snapshot(model: str, revision: str) -> Path:
    manifests = list(Path("/kaggle/input").rglob("cirr_mining_inputs/model_manifest.json"))
    for path in manifests:
        manifest = read_json(path)
        if (manifest["model"], manifest["revision"]) == (model, revision):
            snapshot = path.parent / "checkpoint"
            for name, size in manifest["files"].items():
                if (snapshot / name).stat().st_size != size:
                    raise ValueError(f"Mounted checkpoint file has changed: {name}")
            return snapshot
    raise FileNotFoundError(f"Attach the private {model} snapshot for revision {revision}")


def audit_model(role: str, model_name: str, license_name: str, declared_params: int, model) -> dict:
    from src.models.param_auditor import ParameterBudgetExceededError, PipelineComplianceAuditor

    auditor = PipelineComplianceAuditor()
    try:
        auditor.register_component(role, model_name, license_name, declared_params, model, dtype=PRECISION)
    except ParameterBudgetExceededError:
        # Preserve the failed budget verdict in the offline candidate artifact.
        if role not in {"offline_mining_s1", "offline_mining_reranker"}:
            raise
    return auditor.to_dict()


def load_s1(snapshot: Path):
    import torch
    from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

    model, info = LlavaNextForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True, device_map={"": 0},
    )
    if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Incomplete BGE checkpoint load: {info}")
    processor = LlavaNextProcessor.from_pretrained(snapshot)
    processor.tokenizer.padding_side = "left"
    print(f"S1 model placement: {model.hf_device_map}", flush=True)
    return model.eval(), processor


def s1_encode(model: Any, processor: Any, paths: list[str], batch_size: int, name: str,
              texts: list[str] | None = None, settings: dict | None = None, report: dict | None = None) -> Any:
    from s1_throughput import encode_s1, limits

    prompts = ["[INST]  <image> [/INST]"] * len(paths)
    if texts is not None:
        if len(texts) != len(paths):
            raise ValueError("Mismatched S1 images and texts")
        prompts = [f"[INST] \n <instruct> {S1_PROMPT} <query>  {text} \n <image> [/INST]" for text in texts]
    stats = {} if report is None else report.setdefault(name, {})
    if settings:
        batch_size = limits(settings)["s1_batch"]
    start = time.perf_counter()
    vectors = encode_s1(model, processor, paths, prompts, batch_size,
                        bool(settings and settings["prefetch_images"]), stats)
    print(f"{name}: {len(paths)} in {time.perf_counter() - start:.1f}s {stats}", flush=True)
    return vectors


def score_jobs(reranker: Any, jobs: list[tuple[list[str], str, list[str]]], config: dict,
               report: dict) -> Iterator[list[float]]:
    if config.get("throughput"):
        from s1_throughput import score_windows

        yield from score_windows(reranker, jobs, config["throughput"], report)
    else:
        for refs, text, candidates in jobs:
            yield reranker.score_candidates(refs, text, candidates).tolist()


def query_record(query, dataset, split_paths: dict) -> dict:
    return {
        "base_query_id": f"cirr:{dataset.split}:{query.query_id}", "original_query_id": query.query_id,
        "reference_ids": query.reference_ids, "reference_paths": [split_paths[iid] for iid in query.reference_ids],
        "modification_text": query.modification_text, "anchor_positive": dataset.target_hard[query.query_id],
        "source": "cirr", "split": dataset.split,
    }


def run_s1(config: dict, dataset, split_paths: dict, data_id: str, output: Path) -> None:
    import numpy as np
    import torch
    from src.indexing.faiss_index import OfflineVectorIndex

    split = dataset.split
    data_key = f"cirr_{split}_id"
    if split != config.get("split", "train") or data_id != config[data_key]:
        raise ValueError(f"CIRR {split} snapshot differs from the frozen cohort source")
    gallery = {item.image_id: item.image_path for item in dataset.corpus}
    missing = set(gallery.values()) - set(dataset.resolved_images.values())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} CIRR {split} images, including {min(missing)}")
    by_id = {query.query_id: query for query in dataset.queries}
    queries = [by_id[query_id] for query_id in config["query_ids"]]
    if any(len(query.reference_ids) != 1 or query.reference_ids[0] not in gallery for query in queries):
        raise ValueError(f"The frozen CIRR {split} cohort must use one gallery reference per query")

    start = time.perf_counter()
    model, processor = load_s1(model_snapshot(S1_MODEL, S1_REVISION))
    audit = audit_model("offline_mining_s1", S1_MODEL, "MIT", 7_570_000_000, model)
    load_s = time.perf_counter() - start
    batch_size = config["batch_size"]
    settings, stats = config.get("throughput"), {}
    start = time.perf_counter()
    encoded = s1_encode(model, processor, [gallery[q.reference_ids[0]] for q in queries], batch_size,
                        "S1 query", [q.modification_text for q in queries], settings, stats)
    query_s = time.perf_counter() - start
    np.save(output / "query_embeddings.npy", encoded)
    write_rows(output / "queries.jsonl", (query_record(q, dataset, split_paths) for q in queries))

    image_ids = sorted(gallery)
    frozen_index = config.get("frozen_gallery")
    if frozen_index:
        sources = list(Path("/kaggle/input").rglob("cirr_s1/gallery_index"))
        if len(sources) != 1:
            raise ValueError("Expected one pinned S1 gallery index")
        source = sources[0]
        pinned = read_json(source.parent / "manifest.json")
        if (pinned[data_key], pinned["s1_revision"]) != (data_id, S1_REVISION):
            raise ValueError("Frozen S1 gallery provenance differs")
        if any(file_hash(source / name) != checksum for name, checksum in frozen_index.items()):
            raise ValueError("Frozen S1 gallery checksum differs")
        index = OfflineVectorIndex.load(source)
        if index.image_ids != image_ids or index.image_paths != {iid: split_paths[iid] for iid in image_ids}:
            raise ValueError(f"Frozen S1 index does not match the {split} gallery")
    else:
        start = time.perf_counter()
        vectors = s1_encode(model, processor, [gallery[iid] for iid in image_ids], batch_size, "S1 gallery",
                            settings=settings, report=stats)
        index = OfflineVectorIndex()
        index.build(image_ids, [split_paths[iid] for iid in image_ids], vectors, time.perf_counter() - start)
        index.save(output / "gallery_index")
    if index.backend_used != "faiss_FlatIP":
        raise RuntimeError("CIRR S1 mining requires FAISS FlatIP")

    start = time.perf_counter()
    pools = []
    for query, vector in zip(queries, encoded, strict=True):
        image_ids, scores = index.search(vector, top_k=DEPTH, exclude_ids=set(query.reference_ids))
        if len(image_ids) != DEPTH:
            raise RuntimeError(f"FAISS returned an incomplete shortlist for {query.query_id}")
        pools.append({"base_query_id": f"cirr:{split}:{query.query_id}", "candidates": [
            {"image_id": iid, "image_path": split_paths[iid], "s1_rank": rank, "s1_score": float(score)}
            for rank, (iid, score) in enumerate(zip(image_ids, scores, strict=True), 1)
        ]})
    write_rows(output / "s1_top20.jsonl", pools)
    write_json(output / "manifest.json", {
        **STATUS, "purpose": f"cirr_{split}_candidate_review",
        data_key: data_id, "query_count": len(queries), "depth": DEPTH,
        "cohort_sha256": config["cohort_sha256"], "s1_revision": S1_REVISION, "model_audit": audit,
        "queries_sha256": file_hash(output / "queries.jsonl"), "pools_sha256": file_hash(output / "s1_top20.jsonl"),
        "query_embeddings_shape": list(encoded.shape), "indexing": index.indexing_stats,
        "frozen_gallery": frozen_index, "batch_stats": stats, "throughput": settings,
        "model_load_sec": load_s, "query_encoding_sec": query_s, "search_sec": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "run_config": {key: config[key] for key in ("batch_size", "git_commit", "git_dirty", "source_snapshot")},
    })
    print(f"S1 complete: {len(queries)} queries, {len(pools) * DEPTH} candidates", flush=True)


def run_rerank(config: dict, dataset, split_paths: dict, data_id: str, output: Path, source: Path) -> None:
    import torch
    from src.models.reranker import CrossModalReranker

    split = dataset.split
    data_key = f"cirr_{split}_id"
    if split != config.get("split", "train") or data_id != config[data_key]:
        raise ValueError(f"CIRR {split} snapshot differs from the frozen cohort source")
    manifest = read_json(source / "manifest.json")
    queries_file, pools_file = source / "queries.jsonl", source / "s1_top20.jsonl"
    pinned_manifest = config.get("s1_manifest_sha256")
    if pinned_manifest and file_hash(source / "manifest.json") != pinned_manifest:
        raise ValueError("Mounted S1 artifact does not match the pinned manifest")
    if (manifest.get(data_key) != data_id or manifest["s1_revision"] != S1_REVISION
            or manifest["cohort_sha256"] != config["cohort_sha256"]
            or manifest["queries_sha256"] != file_hash(queries_file) or manifest["pools_sha256"] != file_hash(pools_file)):
        raise ValueError(f"S1 artifact does not match the configured CIRR {split} run")
    queries, pools = rows(queries_file), rows(pools_file)
    if [row["original_query_id"] for row in queries] != config["query_ids"] or len(pools) != len(queries):
        raise ValueError("S1 artifact has an unexpected query roster")
    by_id = {query.query_id: query for query in dataset.queries}
    gallery = {item.image_id: item.image_path for item in dataset.corpus}
    for query, pool in zip(queries, pools, strict=True):
        if (query_record(by_id[query["original_query_id"]], dataset, split_paths) != query
                or pool["base_query_id"] != query["base_query_id"]
                or any(item["image_id"] in query["reference_ids"]
                       or split_paths.get(item["image_id"]) != item["image_path"] for item in pool["candidates"])):
            raise ValueError(f"Invalid shortlist or {split} metadata for {query['base_query_id']}")

    start = time.perf_counter()
    reranker = CrossModalReranker(str(model_snapshot(RERANKER_MODEL, RERANKER_REVISION)), dtype=PRECISION,
                                  batch_size=config["batch_size"], allow_fallback=False)
    audit = audit_model("offline_mining_reranker", RERANKER_MODEL, reranker.license_name,
                       RERANKER_DECLARED_PARAMS, reranker.torch_module)
    load_s = time.perf_counter() - start
    print(f"Loaded {RERANKER_MODEL} in {load_s:.1f}s: {audit['total_parameters']:,} parameters", flush=True)
    start = time.perf_counter()
    complete, selected = [], []
    eligibility = {"train_eligible": False}
    if split == "val":
        eligibility["valid_for_submission"] = False
    stats = {}
    jobs = [([gallery[iid] for iid in q["reference_ids"]], q["modification_text"],
             [gallery[c["image_id"]] for c in pool["candidates"]]) for q, pool in zip(queries, pools, strict=True)]
    results = score_jobs(reranker, jobs, config, stats)
    for count, (query, pool, scores) in enumerate(zip(queries, pools, results, strict=True), 1):
        candidates = pool["candidates"]
        ranked, shortlist = score_pool(candidates, scores)
        for item in ranked + shortlist:
            item.update(is_official_anchor=item["image_id"] == query["anchor_positive"])
        complete.append({**query, "candidates": ranked})
        selected.extend({**query, **candidate, **eligibility} for candidate in shortlist)
        if count == 1 or count % 25 == 0 or count == len(queries):
            print(f"Rerank: {count}/{len(queries)} in {time.perf_counter() - start:.1f}s", flush=True)

    write_rows(output / "queries.jsonl", queries)
    write_rows(output / "reranked_top20.jsonl", complete)
    write_rows(output / "candidates.jsonl", selected)
    table = StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                      for key, value in row.items()} for row in selected)
    atomic(output / "candidates.csv", table.getvalue())
    write_json(output / "manifest.json", {
        **STATUS, "purpose": f"cirr_{split}_candidate_review",
        "s1": manifest, "reranker_revision": RERANKER_REVISION, "reranker_audit": audit,
        "batch_stats": stats, "throughput": config.get("throughput"), "fallback_mode": reranker.using_fallback,
        "query_count": len(queries), "reranked_count": len(queries) * DEPTH, "selected_count": len(selected),
        "reranker_slots_per_query": RERANK_SLOTS, "s1_slots_per_query": S1_SLOTS, "s1_selection_depth": S1_LIMIT,
        "model_load_sec": load_s, "rerank_sec": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "run_config": {key: config.get(key) for key in (
            "batch_size", "git_commit", "git_dirty", "source_snapshot", "s1_manifest_sha256",
        )},
    })
    with ZipFile(output.parent / "cirr-s1-mining-review.zip", "w", compression=ZIP_DEFLATED) as archive:
        for filename in ("queries.jsonl", "reranked_top20.jsonl", "candidates.jsonl", "candidates.csv", "manifest.json"):
            archive.write(output / filename, filename)
    print(f"Shortlist exported for review: {len(selected)} candidate rows", flush=True)


def compare_replay(source: Path, s1: Path, rerank: Path, checksum: str) -> None:
    """Compare the fresh S1 retrieval and the fixed-pool 8B replay independently."""
    import numpy as np

    archive = source.parent / "cirr-s1-mining-review.zip"
    if file_hash(archive) != checksum:
        raise ValueError("Unexpected baseline review archive")
    with ZipFile(archive) as old:
        baseline = json.loads(old.read("manifest.json"))
        previous = [json.loads(line) for line in old.open("reranked_top20.jsonl")]
        selected = [json.loads(line) for line in old.open("candidates.jsonl")]
    current = read_json(rerank / "manifest.json")
    fresh = read_json(s1 / "manifest.json")
    if baseline["s1"] != current["s1"] or baseline["reranker_revision"] != current["reranker_revision"]:
        raise ValueError("Replay did not use the pinned model and pools")

    def scores(row: dict) -> dict[str, float]:
        return {item["image_id"]: item["rerank_score"] for item in row["candidates"]}

    gaps = []
    top1 = same_order = same_s1 = 0
    for before, after, pool in zip(previous, rows(rerank / "reranked_top20.jsonl"), rows(s1 / "s1_top20.jsonl"), strict=True):
        a, b = scores(before), scores(after)
        if (not before["base_query_id"] == after["base_query_id"] == pool["base_query_id"]
                or len(a) != DEPTH or a.keys() != b.keys()):
            raise ValueError("Changed query or candidate IDs in replay")
        gaps.extend(abs(a[i] - b[i]) for i in a)
        top1 += next(iter(a)) == next(iter(b))
        same_order += list(a) == list(b)
        original = sorted(before["candidates"], key=lambda c: c["s1_rank"])
        same_s1 += [c["image_id"] for c in original] == [c["image_id"] for c in pool["candidates"]]
    chosen = rows(rerank / "candidates.jsonl")
    slots = RERANK_SLOTS + S1_SLOTS
    if len(selected) != len(chosen) or len(chosen) != len(previous) * slots:
        raise ValueError("Incomplete shortlist")
    matches = [a["base_query_id"] == b["base_query_id"] and a["image_id"] == b["image_id"]
               for a, b in zip(selected, chosen, strict=True)]
    report = {**STATUS, "purpose": "cirr_val_speed_replay", "baseline_sha256": checksum,
              "queries": len(previous), "pairs": len(gaps), "same_s1_order": same_s1, "same_top1": top1,
              "same_rerank_order": same_order, "same_shortlist_order": sum(
                  all(matches[i:i + slots]) for i in range(0, len(matches), slots)),
              "mean_abs_delta": float(np.mean(gaps)), "max_abs_delta": max(gaps),
              "s1_query_sec": fresh["query_encoding_sec"], "search_sec": fresh["search_sec"],
              "gallery_reused": bool(fresh["frozen_gallery"]), "rerank_sec": current["rerank_sec"],
              "pairs_per_sec": len(gaps) / current["rerank_sec"],
              "rerank_speedup": baseline["rerank_sec"] / current["rerank_sec"],
              "s1_batch_stats": fresh["batch_stats"], "rerank_batch_stats": current["batch_stats"]}
    write_json(rerank.parent / "comparison.json", report)
    print(report, flush=True)


def require_rtx_pro_6000() -> None:
    import torch

    gpus = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    print(f"CUDA hardware: {[(gpu.name, round(gpu.total_memory / 1024 ** 3, 2)) for gpu in gpus]}", flush=True)
    if not gpus or "RTX PRO 6000" not in gpus[0].name.upper():
        raise RuntimeError("This run requires an NVIDIA RTX PRO 6000 assigned as CUDA device 0")


def run(config: dict) -> None:
    require_rtx_pro_6000()
    work = Path("/kaggle/working")
    candidates = Path("/kaggle/input").rglob("cap.rc2.train.json")
    roots = [path.parent.parent for path in candidates if (path.parent.parent / "image_splits/split.rc2.train.json").is_file()]
    if len(roots) != 1:
        raise ValueError(f"Expected one official CIRR train mount, found {roots}")
    dataset, split_paths, data_id = load_train(roots[0])
    output = work / ("cirr_s1" if config["phase"] == "s1" else "cirr_rerank")
    output.mkdir(parents=True, exist_ok=True)
    if config["phase"] == "s1":
        run_s1(config, dataset, split_paths, data_id, output)
    else:
        sources = list(Path("/kaggle/input").rglob("cirr_s1/s1_top20.jsonl"))
        if len(sources) != 1:
            raise ValueError(f"Expected one BGE S1 artifact mount, found {sources}")
        run_rerank(config, dataset, split_paths, data_id, output, sources[0].parent)
