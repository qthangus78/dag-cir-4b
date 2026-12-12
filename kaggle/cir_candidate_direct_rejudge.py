"""Rejudge the locked direct completions that reached the v1 token cap."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

from cir_candidate_generation import TransformersGenerator
from cir_candidate_runtime import FLAGS, WORK, JudgeCalls, audited_model, load_pairs
from cir_candidate_top8 import DIRECT_TOKENS, LABELS, NEGATIVES, direct_request, direct_result
from cir_labels_core import canonical, digest, file_hash, read_json, write_json, write_rows
from cir_labels_runtime import cuda_info, find_cirr, find_qwen, validate_weights

CAP_COUNTS = {"thang-01": 68, "phuc-01": 86, "phuc-02": 91}
PAIR_COUNT = sum(CAP_COUNTS.values())
PREVIOUS_CAP = 96


def load_selection(config: dict, cirr_root: Path) -> tuple[list[dict], dict]:
    prior = config["prior_by_pair"]
    counts = Counter(row["shard"] for row in prior.values())
    if (counts != CAP_COUNTS or set(config["source_shards"]) != set(CAP_COUNTS)
            or digest(sorted(prior)) != config["selection_sha256"]
            or any(row["direct"]["finish_reason"] != "length" or row["direct"]["generated_tokens"] != PREVIOUS_CAP
                   or row["direct"]["pair_id"] != pid for pid, row in prior.items())):
        raise ValueError("Expected the locked set of direct completions capped at 96 tokens")
    pairs, assets = [], {}
    for shard, source_config in config["source_shards"].items():
        shard_pairs, shard_assets = load_pairs(source_config, cirr_root)
        pairs.extend(pair for pair in shard_pairs if prior.get(pair["pair_id"], {}).get("shard") == shard)
        assets.update(shard_assets)
    if len(pairs) != PAIR_COUNT or {pair["pair_id"] for pair in pairs} != prior.keys():
        raise ValueError("Locked capped pairs do not match CIRR train shortlist")
    return pairs, assets


def collect(judge: JudgeCalls, pairs: list[dict]) -> tuple[list[dict], list[str]]:
    by_id = {pair["pair_id"]: pair for pair in pairs}
    if len(by_id) != len(pairs) or by_id.keys() != judge.config["prior_by_pair"].keys():
        raise ValueError("Unexpected rejudge pair IDs")
    pending, results = {}, {}
    for pid, pair in by_id.items():
        path = judge.root / "direct" / f"{pid}.json"
        record = read_json(path) if path.is_file() else None
        if record and record["pair_id"] != pid:
            raise ValueError(f"Wrong pair in checkpoint {pid}")
        if record and record["visual_label"] in LABELS and not record["error"]:
            results[pid] = record
        else:
            pending[pid] = pair
    requests = (direct_request(judge, pair) for pair in pending.values())
    generated = set()
    for pid, output in judge.generator.generate(requests, focused=False):
        if pid not in pending or pid in generated:
            raise RuntimeError(f"Unexpected direct completion for {pid}")
        generated.add(pid)
        result = {"pair_id": pid, **direct_result(output)}
        write_json(judge.root / "direct" / f"{pid}.json", result)
        results[pid] = result
        if len(generated) == 1 or len(generated) % 25 == 0 or len(generated) == len(pending):
            print(f"Direct rejudge: {len(results)}/{len(pairs)} checkpointed", flush=True)
    if generated != pending.keys():
        raise RuntimeError("Generation ended before every pending pair was checkpointed")

    completed, incomplete = [], []
    for pid, pair in by_id.items():
        result = results[pid]
        visual = result["visual_label"]
        if result["error"] or visual not in LABELS:
            incomplete.append(pid)
            continue
        anchor = pair["is_official_anchor"]
        completed.append({**pair, "previous": judge.config["prior_by_pair"][pid], "direct": result,
                          "visual_label": visual, "proposed_label": "positive" if anchor else visual,
                          "anchor_conflict": anchor and visual in NEGATIVES, **FLAGS})
    return completed, incomplete


def run(config: dict) -> None:
    import torch
    import transformers

    started = time.perf_counter()
    if (config["backend"], config["main_batch_size"], config["image_edge"], config["direct_tokens"],
            config["retry_oom"]) != ("transformers", 8, 672, DIRECT_TOKENS, False):
        raise ValueError("Unexpected direct rejudge configuration")
    run_id = digest(config)
    root = WORK / "direct-rejudge" / run_id[:16]
    write_json(root / "run_config.json", {**config, "run_id": run_id, **FLAGS})
    pairs, assets = load_selection(config, find_cirr())
    print(f"Verified {len(pairs)} locked 96-token completions for direct-only rejudging.", flush=True)
    gpu = cuda_info()
    snapshot = find_qwen("32b")
    validate_weights(snapshot, "qwen3_vl")
    load_started = time.perf_counter()
    generator = TransformersGenerator(snapshot, config)
    load_seconds = time.perf_counter() - load_started
    model = generator.inspect_model(lambda item: audited_model(config["qwen"], item, "offline_candidate_judge"))
    rows, incomplete = collect(JudgeCalls(generator, assets, config, root), pairs)
    comparable = [row for row in rows if row["previous"]["direct"]["visual_label"] in LABELS]
    manifest = {
        "run_id": run_id, "selection_sha256": config["selection_sha256"], "status": "incomplete" if incomplete else "complete",
        "pair_count": len(pairs), "complete_pair_count": len(rows), "incomplete_pair_ids": incomplete,
        "direct_tokens": config["direct_tokens"], "previous_direct_tokens": PREVIOUS_CAP,
        "comparable_visual_labels": len(comparable),
        "visual_transitions": dict(Counter(
            f'{row["previous"]["direct"]["visual_label"]}->{row["visual_label"]}' for row in comparable)),
        "capped_again": sum(row["direct"]["finish_reason"] == "length" for row in rows),
        "invalid_direct_responses": sum(not row["direct"]["response_valid"] for row in rows),
        "probability_fallbacks": sum(row["direct"]["probability_fallback"] for row in rows),
        "anchor_conflicts": sum(row["anchor_conflict"] for row in rows),
        "gpu": gpu, "model": model, "transformers": transformers.__version__, "qwen_load_seconds": load_seconds,
        "elapsed_seconds": time.perf_counter() - started, "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **FLAGS,
    }
    if not incomplete:
        write_rows(root / "rejudged_pairs.jsonl", rows)
        manifest["artifact_hashes"] = {name: file_hash(root / name) for name in ("rejudged_pairs.jsonl", "run_config.json")}
    write_json(root / "manifest.json", manifest)
    print(f"Direct rejudge summary: {canonical(manifest)}", flush=True)
