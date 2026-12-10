"""Benchmark a pinned generative teacher on annotated CIRR train pairs only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard

PROMPTS = {
    "cir-condition-judge-v1": (
        "Decide if the candidate satisfies the requested change relative to the reference image(s). "
        "Check the important requested changes and preserved visual properties. "
        "Use unknown when visual evidence is unclear. Return ONLY a compact JSON object: "
        '{"label":"positive|negative|unknown","checks":[{"condition":"short requirement",'
        '"status":"satisfied|violated|uncertain","evidence":"short visual evidence"}]}. '
        "A positive requires every check satisfied; a negative requires a clearly violated check. "
        "Use at most three short checks. Requested change: "
    ),
    "cir-condition-judge-v2": (
        "The reference image(s) come first; the candidate image comes last. "
        "Judge whether the candidate satisfies the requested change relative to the reference(s). "
        "Make one brief check for EVERY explicit requirement, splitting compound requirements when necessary. "
        "Keep the main subject/category consistent with the reference unless the requested change replaces it. "
        "Do not invent extra requirements: exact identity, brand, material, pose or background matches "
        "are required only when the instruction calls for them. "
        "For relative changes, compare reference and candidate directly; ground each check in visible evidence. "
        "The status must agree with the evidence. If an essential property cannot be verified visually, mark it uncertain. "
        "Return ONLY a compact JSON object: "
        '{"label":"positive|negative|unknown","checks":[{"condition":"short requirement",'
        '"status":"satisfied|violated|uncertain","evidence":"short visual evidence"}]}. '
        "Use positive only if all requested requirements are satisfied, negative if at least one is clearly violated, "
        "otherwise unknown. A plausible guess is not visual evidence. Requested change: "
    ),
}

METRIC_INTERPRETATION = (
    "Agreement with CIRR single-target protocol, not independently verified semantic label accuracy. "
    "Negatives are derived group distractors, not explicit human nonmatch annotations. "
    "Do not use protocol negatives as new semantic training labels."
)

SCHEMA_RETRY_REMINDER = (
    "Formatting retry: return ONLY a valid JSON object. Every checks entry must be a complete object "
    "with condition, status and evidence. Ensure label agrees with statuses; use unknown if uncertain."
)


def judge_with_retries(generate: Callable[[dict[str, Any], int], tuple[str, dict[str, Any]]],
                       pair: dict[str, Any], retries: int) -> dict[str, Any]:
    """Retry invalid output only; never select a response using the known label."""
    if type(retries) is not int or retries < 0:
        raise ValueError("schema_retries must be a nonnegative integer")
    attempts = []
    for attempt in range(retries + 1):
        raw, diagnostics = generate(pair, attempt)
        error = None
        try:
            judgment = parse_judgment(raw)
        except (ValueError, TypeError) as exc:
            judgment, error = {"label": "unknown", "checks": []}, f"{type(exc).__name__}: {exc}"
        attempts.append({"raw": raw, "schema_error": error, **diagnostics})
        if error is None:
            break  # Valid unknowns/disagreements must not be retried.
    return {"judgment": judgment, "raw": raw, "schema_error": error, **diagnostics,
            "attempts": attempts, "total_generated_tokens": sum(a["generated_tokens"] for a in attempts)}


def parse_judgment(raw: str) -> dict[str, Any]:
    """Reject malformed or contradictory judgments instead of manufacturing labels."""
    value = raw.strip()
    if value.startswith("```json") and value.endswith("```"):
        value = value[7:-3].strip()
    item = json.loads(value)
    if not isinstance(item, dict) or item.get("label") not in {"positive", "negative", "unknown"}:
        raise ValueError("Expected a valid label")
    checks = item.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Expected nonempty checks")
    for check in checks:
        if not isinstance(check, dict) or check.get("status") not in {"satisfied", "violated", "uncertain"}:
            raise ValueError("Invalid condition status")
        if not isinstance(check.get("condition"), str) or not check["condition"].strip():
            raise ValueError("Missing condition")
        if not isinstance(check.get("evidence"), str) or not check["evidence"].strip():
            raise ValueError("Missing visual evidence")
    statuses = {check["status"] for check in checks}
    if item["label"] == "positive" and statuses != {"satisfied"}:
        raise ValueError("Positive judgment has unmet conditions")
    if item["label"] == "negative" and "violated" not in statuses:
        raise ValueError("Negative judgment has no violated condition")
    return {"label": item["label"], "checks": checks}


def annotated_pairs(dataset: CIRRDataset, limit: int, seed: int) -> list[dict[str, Any]]:
    """Sample targets/protocol distractors; hide annotations from the teacher."""
    if limit < 1:
        raise ValueError("query limit must be positive")
    paths = {item.image_id: item.image_path for item in dataset.corpus}
    eligible = [q for q in dataset.queries if q.query_id in dataset.qrels
                and dataset.qrels[q.query_id].positive_ids and dataset.qrels[q.query_id].hard_negative_ids]
    rng = random.Random(seed)
    chosen = rng.sample(eligible, min(limit, len(eligible)))
    pairs = []
    for query in chosen:
        rel = dataset.qrels[query.query_id]
        candidates = [(rng.choice(sorted(rel.positive_ids)), "positive"),
                      (rng.choice(sorted(rel.hard_negative_ids)), "negative")]
        rng.shuffle(candidates)
        for candidate, known in candidates:
            pairs.append({"query_id": query.query_id, "reference_ids": query.reference_ids,
                          "reference_paths": query.reference_paths, "instruction": query.modification_text,
                          "candidate_id": candidate, "candidate_path": paths[candidate], "known_label": known,
                          "known_label_source": "cirr_target_hard" if known == "positive" else "cirr_group_distractor_protocol"})
    if not pairs:
        raise ValueError("No annotated positive/negative pairs available")
    return pairs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if rows and all(r["known_label"] == "unjudged" for r in rows):
        return {"pairs": len(rows), "schema_errors": sum(r.get("schema_error") is not None for r in rows),
                "label_counts": dict(Counter(r["judgment"]["label"] for r in rows)),
                "scope": "unjudged CIRR train candidates; no accuracy/precision ground truth"}
    if any(r["known_label"] not in {"positive", "negative"} for r in rows):
        raise ValueError("Do not mix judged and unjudged benchmark metrics")
    confusion = Counter((r["known_label"], r["judgment"]["label"]) for r in rows)
    decided = sum(r["judgment"]["label"] != "unknown" for r in rows)
    correct = sum(r["judgment"]["label"] == r["known_label"] for r in rows)
    tp = confusion["positive", "positive"]
    fp = confusion["negative", "positive"]
    fn = sum(r["known_label"] == "positive" and r["judgment"]["label"] != "positive" for r in rows)
    return {"pairs": len(rows), "correct": correct, "decided": decided,
            "coverage": decided / len(rows) if rows else None,
            "accuracy_all_including_abstentions": correct / len(rows) if rows else None,
            "accuracy_decided": correct / decided if decided else None,
            "positive_precision": tp / (tp + fp) if tp + fp else None,
            "positive_recall_including_abstentions": tp / (tp + fn) if tp + fn else None,
            "schema_errors": sum(r.get("schema_error") is not None for r in rows),
            "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
            "scope": "balanced annotated CIRR train pairs; no claim about unjudged gallery or PinPoint"}


def messages_for(pair: dict[str, Any], prompt_version: str = "cir-condition-judge-v1") -> list[dict[str, Any]]:
    from PIL import Image
    content: list[dict[str, Any]] = []
    for index, path in enumerate(pair["reference_paths"], 1):
        content.append({"type": "text", "text": f"Reference image {index}:"})
        with Image.open(path) as picture:
            content.append({"type": "image", "image": picture.convert("RGB")})
    content.append({"type": "text", "text": "Candidate image:"})
    with Image.open(pair["candidate_path"]) as picture:
        content.append({"type": "image", "image": picture.convert("RGB")})
    # Deliberately no IDs, group membership or known labels in model input.
    content.append({"type": "text", "text": PROMPTS[prompt_version] + pair["instruction"]})
    return [{"role": "user", "content": content}]


def digest_pairs(pairs: list[dict[str, Any]]) -> str:
    """Hash the actual selected inputs, including image bytes."""
    sha = hashlib.sha256()
    for pair in pairs:
        # Preserve the original digest when adding provenance/diagnostic fields.
        sha.update(json.dumps({k: pair[k] for k in ("query_id", "reference_ids", "instruction", "candidate_id", "known_label")},
                              sort_keys=True).encode())
        for path in [*pair["reference_paths"], pair["candidate_path"]]:
            sha.update(Path(path).read_bytes())
    return sha.hexdigest()


def parameter_devices(model: Any) -> dict[str, str]:
    """Inspect real placement, including Transformers releases without hf_device_map."""
    devices = sorted({str(p.device) for p in model.parameters()})
    if not devices or any(device in {"cpu", "meta", "disk"} for device in devices):
        raise RuntimeError(f"Teacher parameters must reside on CUDA: {devices}")
    if any(not device.startswith("cuda:") for device in devices):
        raise RuntimeError(f"Unsupported teacher device: {devices}")
    return {f"parameter_device_{i}": device for i, device in enumerate(devices)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/offline_teacher_benchmark.yaml")
    parser.add_argument("--profile", default="local_8b_nf4")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-queries", type=int)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--candidate-manifest-sha256")
    parser.add_argument("--reservation", type=Path)
    parser.add_argument("--reservation-sha256")
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    schema_retries = config.get("schema_retries", 0)
    if type(schema_retries) is not int or schema_retries < 0:
        raise ValueError("schema_retries must be a nonnegative integer")
    profile = config["profiles"][args.profile]
    if config["prompt_version"] not in PROMPTS:
        raise ValueError("Unsupported prompt_version")
    if config["scope"] != "offline_data_preparation" or profile["license"] != "Apache-2.0":
        raise ValueError("Unapproved teacher scope/license")
    DatasetSplitGuard.assert_trainable("CIRR train offline teacher benchmark", args.data_dir)
    data_started = time.perf_counter()
    dataset = CIRRDataset(args.data_dir, split="train", for_training=True)
    # Reject paths escaping the guarded dataset root, including symlink targets.
    for path in [c.image_path for c in dataset.corpus] + [p for q in dataset.queries for p in q.reference_paths]:
        Path(path).resolve().relative_to(args.data_dir.resolve())
    query_limit = config["query_limit"] if args.limit_queries is None else args.limit_queries
    pairs = annotated_pairs(dataset, query_limit, config["seed"])
    calibration_pairs = pairs
    audit = None
    if config.get("selection_manifest"):
        if args.limit_queries is not None:
            raise ValueError("Cannot subset a frozen audit with --limit-queries")
        from src.data.group_holdout import load_selection, method_for
        pairs, calibration_pairs, audit = load_selection(dataset, ROOT / config["selection_manifest"],
            method_for(config, args.profile, PROMPTS[config["prompt_version"]]), config["selection_manifest_sha256"])
        if config.get("batch_policy") != audit["frozen_batch_policy"]:
            raise ValueError("Audit batch policy differs from the frozen selection")
        query_limit = audit["groups"]
    training_manifest = None
    if args.candidate_manifest:
        if audit or args.limit_queries is not None or not all((args.candidate_manifest_sha256,
                args.reservation, args.reservation_sha256)):
            raise ValueError("Training candidates require a hash and reservation, without audit/subset overrides")
        from src.data.student_ablation import load_candidates
        from src.data.group_holdout import method_for
        val = CIRRDataset(args.data_dir, split="val", for_training=False)
        pairs, training_manifest = load_candidates(dataset, val, args.candidate_manifest,
            args.candidate_manifest_sha256, args.reservation, args.reservation_sha256,
            method_for(config, args.profile, PROMPTS[config["prompt_version"]]))
        calibration_pairs = pairs[:16]  # Train-only sizing, never CIRR val or reserved audit.
        query_limit = len({p["query_id"] for p in pairs})
    interpretation = ("Unjudged training candidates: no semantic accuracy measured; original CIRR labels are preserved."
                      if training_manifest else METRIC_INTERPRETATION)
    data_seconds = time.perf_counter() - data_started
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    # Optional Hub kernels may fetch extra code and require Triton on Windows.
    # Keep the benchmark reproducible with local weights and native PyTorch SDPA.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no model substitution is permitted")
    memory = profile["gpu_memory_gib"]
    if torch.cuda.device_count() < len(memory):
        raise RuntimeError(f"Profile requires {len(memory)} GPUs")
    for index, budget in enumerate(memory):
        if budget * 2**30 > torch.cuda.get_device_properties(index).total_memory:
            raise RuntimeError(f"GPU {index} is too small for this profile's memory budget")
    dtype = getattr(torch, profile["dtype"])
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Profile requires BF16; use the FP16 T4 profile")
    torch.manual_seed(config["seed"])
    packages = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "Pillow", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit, status = None, "source archive without git metadata"
    provenance = {"scope": config["scope"], "profile": args.profile, "teacher": profile,
                  "config": config, "dataset": "CIRR", "split": "train", "selection_sha256": digest_pairs(pairs),
                  "query_limit": query_limit,
                  "model_mode": {"valid_for_submission": False, "fallback_mode": False,
                                 "reason": "offline teacher benchmark; no retrieval submission"},
                  "packages": packages, "python": sys.version, "command": sys.argv,
                  "git_commit": commit, "git_status": status,
                  "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "hub_kernels": False, "offline": True,
                  "metric_interpretation": interpretation,
                  "prompt_sha256": hashlib.sha256(PROMPTS[config["prompt_version"]].encode()).hexdigest(),
                  "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    if audit:
        provenance["audit"] = {"manifest_sha256": config["selection_manifest_sha256"], "groups": audit["groups"],
                               "role": audit["role"], "independence_scope": audit["independence_scope"],
                               "history_limit": audit["history_limit"]}
    if training_manifest:
        if digest_pairs(pairs) != training_manifest["selection_sha256"]:
            raise ValueError("Training candidate input digest mismatch")
        provenance["candidate_manifest_sha256"] = args.candidate_manifest_sha256
        provenance["reservation_sha256"] = args.reservation_sha256
        (args.output_dir / "candidate_manifest.json").write_bytes(args.candidate_manifest.read_bytes())
    (args.output_dir / "run_config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (args.output_dir / "runner_source.py").write_bytes(Path(__file__).read_bytes())
    if audit:
        (args.output_dir / "selection_manifest.json").write_bytes((ROOT / config["selection_manifest"]).read_bytes())
    print(f"[data] {len(pairs)} input pairs; inputs validated; loading {profile['model']}", flush=True)
    from huggingface_hub import snapshot_download
    from verify_teacher_snapshot import SNAPSHOT_PATTERNS, verify_snapshot
    snapshot = str(args.model_path.resolve()) if args.model_path else snapshot_download(
        profile["model"], revision=profile["revision"], local_files_only=True, allow_patterns=SNAPSHOT_PATTERNS)
    # A provided path must be the complete snapshot identified by the configured revision.
    # Verify metadata/tensor content against a checksum manifest for portable offline mounts.
    verify_started = time.perf_counter()
    verify_snapshot(Path(snapshot), profile)
    snapshot_verify_seconds = time.perf_counter() - verify_started
    options: dict[str, Any] = {"dtype": dtype, "device_map": "auto", "local_files_only": True,
                               "max_memory": {i: f"{n}GiB" for i, n in enumerate(memory)},
                               "attn_implementation": "sdpa", "use_kernels": False}
    if profile["quantization"] == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=profile["skip_quantization_modules"])
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot, **options).eval()
    mapping = parameter_devices(model)
    if len(memory) > 1 and set(mapping.values()) != {f"cuda:{i}" for i in range(len(memory))}:
        raise RuntimeError(f"Multi-GPU profile did not place parameters on every requested GPU: {mapping}")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                         size={"shortest_edge": config["min_pixels"], "longest_edge": config["max_pixels"]})
    processor_size = processor.image_processor.to_dict()["size"]
    provenance["effective_processor_size"] = processor_size
    provenance["generation"] = {"do_sample": False, "max_new_tokens": config["max_new_tokens"]}
    (args.output_dir / "run_config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    load_seconds = time.perf_counter() - started
    load_peaks = [{"gpu": i, "allocated_gib": torch.cuda.max_memory_allocated(i) / 2**30,
                   "reserved_gib": torch.cuda.max_memory_reserved(i) / 2**30} for i in range(len(memory))]
    print(f"[model] loaded in {load_seconds:.1f}s; device map {mapping}", flush=True)

    def generate(pair: dict[str, Any], attempt: int = 0) -> tuple[str, dict[str, Any]]:
        messages = messages_for(pair, config["prompt_version"])
        if attempt:
            messages[0]["content"].append({"type": "text", "text": SCHEMA_RETRY_REMINDER})
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda:0")
        diagnostics = {"input_tokens": int(inputs.input_ids.shape[1]),
                       "image_grid_thw": inputs.image_grid_thw.detach().cpu().tolist()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
        generated = output[:, inputs.input_ids.shape[1]:]
        diagnostics.update(generated_tokens=int(generated.shape[1]),
                           reached_token_limit=int(generated.shape[1]) >= config["max_new_tokens"])
        return processor.batch_decode(generated, skip_special_tokens=True)[0], diagnostics

    def generate_many(batch: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        from teacher_batching import completion_length
        conversations = [messages_for(p, config["prompt_version"]) for p in batch]
        inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                               processor_kwargs={"padding": True}, return_dict=True,
                                               return_tensors="pt").to("cuda:0")
        grids = inputs.image_grid_thw.detach().cpu().tolist()
        input_lengths = inputs.attention_mask.sum(dim=1).tolist()
        width = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
        generated = output[:, width:].detach().cpu().tolist()
        eos = model.generation_config.eos_token_id
        eos_set = set(eos if isinstance(eos, list) else [eos])
        result, offset = [], 0
        for index, (pair, tokens) in enumerate(zip(batch, generated)):
            length = completion_length(tokens, eos_set, processor.tokenizer.pad_token_id)
            images = len(pair["reference_paths"]) + 1
            result.append((processor.tokenizer.decode(tokens[:length], skip_special_tokens=True),
                           {"input_tokens": int(input_lengths[index]), "padded_input_tokens": int(width),
                            "image_grid_thw": grids[offset:offset + images], "generated_tokens": length,
                            "reached_token_limit": length >= config["max_new_tokens"]}))
            offset += images
        if offset != len(grids):
            raise ValueError("Image grid does not align with batched conversations")
        for i in range(len(memory)):
            torch.cuda.synchronize(i)
        return result

    batch_policy = config.get("batch_policy")
    calibration_records, calibration_seconds = [], 0.0
    chosen_batch = 1
    if batch_policy:
        if schema_retries:
            raise ValueError("Batched audit requires schema_retries=0")
        processor.tokenizer.padding_side = "left"
        import gc
        def cleanup() -> None:
            gc.collect()
            torch.cuda.empty_cache()
        started_calibration = time.perf_counter()
        chosen_batch = 0
        for size in batch_policy["candidates"]:
            if type(size) is not int or size < 1:
                raise ValueError("Invalid batch calibration candidate")
            cleanup()
            for i in range(len(memory)):
                torch.cuda.reset_peak_memory_stats(i)
            started_probe = time.perf_counter()
            failed = False
            try:
                generate_many([calibration_pairs[i % len(calibration_pairs)] for i in range(size)])
            except torch.cuda.OutOfMemoryError:
                failed = True
            record = {"batch_size": size, "seconds": time.perf_counter() - started_probe, "oom": failed,
                      "allocated_gib": [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(len(memory))],
                      "reserved_gib": [torch.cuda.max_memory_reserved(i) / 2**30 for i in range(len(memory))],
                      "free_after_gib": [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(len(memory))]}
            calibration_records.append(record)
            print("[batch calibration] " + json.dumps(record), flush=True)
            if failed or max(record["allocated_gib"]) > batch_policy["target_allocated_gib"] or min(record["free_after_gib"]) < batch_policy["min_free_gib"]:
                cleanup()
                break
            chosen_batch = size
        if not chosen_batch:
            raise RuntimeError("No calibration batch satisfies the memory policy")
        cleanup()
        calibration_seconds = time.perf_counter() - started_calibration
        provenance["batch_calibration"] = {"selected": chosen_batch, "probes": calibration_records,
                                            "source": "recorded development pairs only" if audit else
                                            ("training candidates for memory calibration only" if training_manifest else "development smoke pairs")}
        (args.output_dir / "run_config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    started = time.perf_counter()
    if batch_policy:
        generate_many([calibration_pairs[i % len(calibration_pairs)] for i in range(chosen_batch)])
    else:
        generate(pairs[0])  # Separate warmup from measured pair latency.
    for i in range(len(memory)):
        torch.cuda.synchronize(i)
    warmup_seconds = time.perf_counter() - started
    for i in range(len(memory)):
        torch.cuda.reset_peak_memory_stats(i)
    rows = []
    batch_records, oom_failures = [], []
    with (args.output_dir / "judgments.jsonl").open("w", encoding="utf-8") as stream:
        def measured_results():
            if batch_policy:
                from teacher_batching import adaptive_batches
                for batch_id, (chunk, outputs, elapsed) in enumerate(adaptive_batches(pairs, chosen_batch,
                         generate_many, torch.cuda.OutOfMemoryError, cleanup, oom_failures), 1):
                    batch_records.append({"batch_id": batch_id, "pairs": len(chunk), "seconds": elapsed})
                    for pair, output in zip(chunk, outputs):
                        result = judge_with_retries(lambda p,a: output, pair, 0)
                        result.update(batch_id=batch_id, batch_size=len(chunk))
                        yield pair, result, elapsed
            else:
                for pair in pairs:
                    started = time.perf_counter()
                    result = judge_with_retries(generate, pair, schema_retries)
                    for i in range(len(memory)):
                        torch.cuda.synchronize(i)
                    yield pair, result, time.perf_counter() - started
        for index, (pair, result, elapsed) in enumerate(measured_results(), 1):
            row = {**pair, **result, "latency_seconds": elapsed}
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[pair {index}/{len(pairs)}] {result['judgment']['label']} vs {pair['known_label']}; {elapsed:.2f}s", flush=True)
    import numpy as np
    latencies = [r["latency_seconds"] for r in rows]
    report = {**summarize(rows), "load_seconds": load_seconds, "load_gpu_peaks": load_peaks,
              "metric_interpretation": interpretation, "effective_processor_size": processor_size,
              "dataset_prepare_seconds": data_seconds, "snapshot_verify_seconds": snapshot_verify_seconds,
              "token_limit_hits": sum(r["reached_token_limit"] for r in rows),
              "initial_schema_errors": sum(r["attempts"][0]["schema_error"] is not None for r in rows),
              "retry_generations": sum(len(r["attempts"]) - 1 for r in rows),
              "recovered_schema_pairs": sum(r["attempts"][0]["schema_error"] is not None and r["schema_error"] is None for r in rows),
              "total_generated_tokens": sum(r["total_generated_tokens"] for r in rows),
              "any_attempt_token_limit_hits": sum(a["reached_token_limit"] for r in rows for a in r["attempts"]),
              "warmup_pairs_excluded": chosen_batch if batch_policy else 1, "warmup_seconds": warmup_seconds,
              "latency_mean_seconds": float(np.mean(latencies)), "latency_p95_seconds": float(np.percentile(latencies, 95)),
              "gpu_peaks": [{"gpu": i, "allocated_gib": torch.cuda.max_memory_allocated(i) / 2**30,
                             "reserved_gib": torch.cuda.max_memory_reserved(i) / 2**30} for i in range(len(memory))],
              "device_map": mapping, "model_mode": provenance["model_mode"],
              "model_storage_gib": model.get_memory_footprint() / 2**30,
              "quantized_linear_modules": sum(type(m).__name__ == "Linear4bit" for m in model.modules()),
              "parameter_count_source": "HF safetensors architecture metadata, not packed NF4 tensor count"}
    if batch_policy:
        inference_seconds = sum(b["seconds"] for b in batch_records) + sum(b["seconds"] for b in oom_failures)
        report.update(selected_batch_size=chosen_batch, batch_calibration=calibration_records,
                      calibration_seconds=calibration_seconds, batches=batch_records, oom_batches=oom_failures,
                      inference_wall_seconds=inference_seconds, throughput_pairs_per_second=len(rows) / inference_seconds,
                      latency_semantics="shared batch-completion latency per pair; do not sum row latencies for throughput")
    (args.output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
