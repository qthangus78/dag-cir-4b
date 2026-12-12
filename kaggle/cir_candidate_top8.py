"""Judge the locked Top 8 with the pilot's source pass and one direct fallback."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
import re
import time
from zipfile import ZIP_DEFLATED, ZipFile

from cir_candidate_generation import Completion, GenerationRequest, TransformersGenerator
from cir_candidate_judge import original_label
from cir_candidate_runtime import (FLAGS, WORK, JudgeCalls, VisionCall, audited_model, call_record,
                                    image_messages, load_pairs, rank_pairs)
from cir_candidate_sources import verify_sources
from cir_labels_core import canonical, digest, file_hash, read_json, write_json, write_rows
from cir_labels_runtime import INPUT, cuda_info, find_cirr, find_qwen, validate_weights

DIRECT = """Decide whether image 2 satisfies the original modification of reference image 1.
Compare both images, including counts and relative changes. Allow alternative valid matches.
Allow incidental changes unless the wording requires the detail to stay.
Choose A if all mandatory changes and necessary continuity are visibly satisfied.
Choose B only when you can quote a requirement from the modification and point to visible
evidence that image 2 violates it.
Choose U if a decisive detail cannot be verified, including when it is occluded or out of frame.
Your first token must be the single letter A, B, or U. Immediately follow it with a newline.
On the next line, give the quote and one short observation grounded in the images.
No markdown or other text."""


DIRECT_EXAMPLES = """Illustrative examples, separate from the current images and modification.

Modification: "Show two birds on a branch."
Example image 2: two birds sit on one branch. The background differs from image 1.
Answer:
A
"two birds on a branch" — Two birds sit on the same branch.

Modification: "Move the cup to the left of the plate."
Example image 2: the cup is clearly visible to the right of the plate.
Answer:
B
"to the left of the plate" — The cup is to the right of the plate.

Modification: "Show a dog with a red collar."
Example image 2: the dog's neck is hidden behind a blanket.
Answer:
U
"red collar" — The blanket hides the dog's neck, so the collar color cannot be verified.

Now judge only the actual images and modification supplied with this request."""


DIRECT_LABELS = {"A": "positive", "B": "negative", "U": "uncertain"}

LABELS = {"positive", "negative", "hard_negative"}
NEGATIVES = {"negative", "hard_negative"}
DIRECT_TOKENS = 900


def direct_request(judge: JudgeCalls, pair: dict) -> GenerationRequest:
    image_ids = [pair["reference_id"], pair["candidate_id"]]
    prompt = f"{DIRECT}\n\n{DIRECT_EXAMPLES}" if judge.config.get("direct_few_shot", False) else DIRECT
    messages = image_messages([judge.resized(image_id) for image_id in image_ids],
                              (prompt, {"modification": pair["modification"]}), [])
    uuids = [f'cirr-train:{judge.config["image_edge"]}:{image_id}' for image_id in image_ids]
    return GenerationRequest(pair["pair_id"], messages, uuids, judge.config["direct_tokens"], ("A", "B"))


def parse_direct_response(text: str) -> re.Match[str] | None:
    return re.fullmatch(r"[ \t]*([ABU])[ \t]*\r?\n[ \t]*([^\r\n]+?)[ \t]*(?:\r?\n)?", text)


def direct_result(output: Completion) -> dict:
    match = parse_direct_response(output.text)
    first_token = (output.first_token_text or "").strip(" \t")
    raw_label = DIRECT_LABELS.get(first_token)
    valid = bool(match and match[1] == first_token and match[2].strip())
    probabilities = output.first_token_probabilities or {}
    binary = {}
    for key in ("A", "B"):
        value = probabilities.get(key)
        binary[key] = value if type(value) in (int, float) and 0 <= value <= 1 and isfinite(value) else None
    a, b = binary["A"], binary["B"]
    error = "missing_or_invalid_first_token_probabilities" if a is None or b is None or a + b > 1.000001 else None
    fallback = not error and (not valid or raw_label == "uncertain")
    label = None
    if fallback:
        label = "positive" if a >= b else "negative"
    elif not error:
        label = raw_label
    return {"visual_label": label, "original_label": raw_label, "raw": output.text,
            "first_token": output.first_token_text, "observation": match[2].strip() if valid else None,
            "response_valid": valid, "first_token_probabilities": binary,
            "probability_fallback": fallback,
            "probability_fallback_reason": ("model_uncertain" if valid else "invalid_direct_response")
            if fallback else None, "error": error, "generated_tokens": output.generated_tokens,
            "prompt_tokens": output.prompt_tokens, "finish_reason": output.finish_reason}


def collect(judge: JudgeCalls, pairs: list[dict]) -> tuple[list[dict], dict]:
    root, config = judge.root, judge.config
    started = time.perf_counter()
    by_id = {pair["pair_id"]: pair for pair in pairs}
    if len(by_id) != len(pairs):
        raise ValueError("Duplicate pair_id in the locked shortlist")

    def requests(pair_ids: list[str], *, direct: bool) -> Iterator[GenerationRequest]:
        for pid in pair_ids:
            pair = by_id[pid]
            if direct:
                yield direct_request(judge, pair)
                continue
            request = judge.request(VisionCall(pair, "main"))
            image_ids = [pair["reference_id"], pair["candidate_id"]]
            messages = image_messages([judge.resized(image_id) for image_id in image_ids], request, [])
            uuids = [f'cirr-train:{config["image_edge"]}:{image_id}' for image_id in image_ids]
            yield GenerationRequest(pid, messages, uuids, config["main_tokens"])

    first = {}
    for pid in by_id:
        path = root / "first_pass" / f"{pid}.json"
        if path.is_file():
            first[pid] = read_json(path)
            if first[pid]["pair_id"] != pid or first[pid]["variant"] != "main":
                raise ValueError(f"Invalid first-pass checkpoint for {pid}")
    pending = [pid for pid in by_id if pid not in first]
    for count, (pid, output) in enumerate(judge.generator.generate(requests(pending, direct=False), focused=False), 1):
        pair = by_id[pid]
        call = VisionCall(pair, "main")
        request = judge.request(call)
        record = call_record(judge.key(call, request), call, request, output, config["main_tokens"],
                             config["judge_sources"][pair["query_id"]])
        write_json(root / "first_pass" / f"{pid}.json", record)
        first[pid] = record
        if count == 1 or count % 100 == 0 or count == len(pending):
            print(f"First pass: {len(first)}/{len(pairs)} checkpointed", flush=True)
    if first.keys() != by_id.keys():
        raise RuntimeError("First pass ended before all pairs were checkpointed")

    main_seconds = time.perf_counter() - started
    labels = {pid: original_label(record["result"], by_id[pid]["modification"]) for pid, record in first.items()}
    reasons = {pid: first[pid]["error_kind"] or "uncertain" for pid in by_id if labels[pid] not in LABELS}
    direct = {}
    for pid, reason in reasons.items():
        path = root / "direct" / f"{pid}.json"
        if path.is_file():
            record = read_json(path)
            if record["pair_id"] != pid or record["route_reason"] != reason:
                raise ValueError(f"Invalid direct checkpoint for {pid}")
            if record["visual_label"] in LABELS and not record["error"]:
                direct[pid] = record
    pending = [pid for pid in reasons if pid not in direct]
    for count, (pid, output) in enumerate(judge.generator.generate(requests(pending, direct=True), focused=False), 1):
        record = {"pair_id": pid, "route_reason": reasons[pid], **direct_result(output)}
        if record["error"]:
            write_json(root / "direct_errors" / f"{pid}.json", record)
            print(f"Direct checkpoint error for {pid}: {record['error']}", flush=True)
        write_json(root / "direct" / f"{pid}.json", record)
        direct[pid] = record
        if count == 1 or count % 100 == 0 or count == len(pending):
            print(f"Direct: {len(direct)}/{len(reasons)} checkpointed", flush=True)

    rows, incomplete = [], []
    for pid, pair in by_id.items():
        outcome = direct.get(pid)
        label = outcome["visual_label"] if outcome else labels[pid]
        if label not in LABELS:
            incomplete.append(pid)
            continue
        anchor = pair["is_official_anchor"]
        conflict = anchor and label in NEGATIVES
        checklist = first[pid]["result"]
        rows.append({**pair, "first_pass": {**first[pid], "original_label": labels[pid]},
                     "checks": checklist["checks"] if checklist else [], "logic": checklist["logic"] if checklist else None,
                     "direct": outcome, "route_reason": reasons.get(pid),
                     "probability_fallback": bool(outcome and outcome["probability_fallback"]),
                     "visual_label": label, "proposed_label": "positive" if anchor else label,
                     "anchor_conflict": conflict, "manual_review": conflict,
                     "exclude_from_negative": anchor or label == "positive", **FLAGS})
    valid = sum(record["result"] is not None for record in first.values())
    summary = {
        "pair_count": len(pairs), "first_pass_valid": valid, "first_pass_valid_rate": valid / len(pairs),
        "direct_due_to_error": sum(reason != "uncertain" for reason in reasons.values()),
        "direct_due_to_uncertain": sum(reason == "uncertain" for reason in reasons.values()),
        "direct_probability_fallback_count": sum(row["probability_fallback"] for row in rows),
        "anchors_judged_negative_before_override": sum(row["anchor_conflict"] for row in rows),
        "complete_pair_count": len(rows), "incomplete_pair_ids": incomplete,
        "first_pass_seconds": main_seconds, "direct_seconds": time.perf_counter() - started - main_seconds,
    }
    return rows, summary


def export(root: Path, rows: list[dict], summary: dict) -> dict:
    manifest = {**summary, "status": "incomplete", **FLAGS}
    if not manifest["incomplete_pair_ids"]:
        if (len(rows) != manifest["pair_count"] or len({row["pair_id"] for row in rows}) != len(rows)
                or any(row["visual_label"] not in LABELS or row["proposed_label"] not in LABELS for row in rows)):
            raise ValueError("Final export requires exactly one concrete result per locked pair")
        ranking = rank_pairs(rows)
        write_rows(root / "proposals.jsonl", rows)
        write_rows(root / "ranking_proposals.jsonl", ranking)
        manifest.update(status="complete", ranking_pairs=len(ranking),
                        proposed=dict(Counter(row["proposed_label"] for row in rows)),
                        artifact_hashes={name: file_hash(root / name) for name in (
                            "run_config.json", "proposals.jsonl", "ranking_proposals.jsonl")})
    write_json(root / "manifest.json", manifest)
    return manifest


def restore_checkpoints(root: Path, run_id: str) -> None:
    relative = f"cirr_candidate_judge/{run_id[:16]}/run"
    paths = {path.resolve() for pattern in (f"datasets/*/*/{relative}", f"*/{relative}")
             for path in INPUT.glob(pattern)}
    if len(paths) > 1:
        raise ValueError("Multiple mounted checkpoints for the same Top 8 run")
    if paths:
        source, = paths
        if read_json(source / "run_config.json")["run_id"] != run_id:
            raise ValueError("Mounted checkpoint belongs to another configuration")
        for folder in ("first_pass", "direct", "direct_errors"):
            for path in (source / folder).glob("*.json"):
                target = root / folder / path.name
                if not target.exists():
                    write_json(target, read_json(path))


def run(config: dict) -> None:
    import torch
    import transformers

    started = time.perf_counter()
    if (config["backend"], config["main_batch_size"], config["image_edge"], config["main_tokens"],
            config["direct_tokens"], config["anchor_cap"], config["retry_oom"]) != (
            "transformers", 8, 672, 900, DIRECT_TOKENS, 0, False):
        raise ValueError("Unexpected source-ID Top 8 configuration")
    run_id = digest(config)
    root = WORK / run_id[:16] / "run"
    manifest_path = root / "run_config.json"
    restore_checkpoints(root, run_id)
    resumed = manifest_path.is_file() or (root / "first_pass").exists()
    if manifest_path.is_file() and read_json(manifest_path)["run_id"] != run_id:
        raise ValueError("Checkpoint directory belongs to another configuration")
    write_json(manifest_path, {**config, "run_id": run_id, **FLAGS})
    pairs, assets = load_pairs(config, find_cirr())
    by_query = {pair["query_id"]: pair["modification"] for pair in pairs}
    if len(pairs) != config["cohort_size"] * 8 or by_query.keys() != config["judge_sources"].keys():
        raise ValueError("Source index and locked Top 8 pairs differ")
    for qid, modification in by_query.items():
        verify_sources(qid, modification, config["judge_sources"][qid])
    print(f"Verified source IDs for {len(pairs)} locked shortlist pairs.", flush=True)

    gpu = cuda_info()
    snapshot = find_qwen("32b")
    validate_weights(snapshot, "qwen3_vl")
    load_started = time.perf_counter()
    generator = TransformersGenerator(snapshot, config)
    load_seconds = time.perf_counter() - load_started
    audit = generator.inspect_model(lambda model: audited_model(config["qwen"], model, "offline_candidate_judge"))
    rows, summary = collect(JudgeCalls(generator, assets, config, root), pairs)
    manifest = export(root, rows, {**summary, "run_id": run_id, "resumed": resumed,
                      "paired_sample_sha256": digest([pair["pair_id"] for pair in pairs]), "gpu": gpu, "model": audit,
                      "qwen_load_seconds": load_seconds, "transformers": transformers.__version__,
                      "elapsed_seconds": time.perf_counter() - started,
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    if manifest["status"] == "complete":
        path = root.parent / "cirr-candidate-judge-top8.zip"
        temporary = path.with_suffix(".tmp")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for name in ("manifest.json", *manifest["artifact_hashes"]):
                archive.write(root / name, name)
        temporary.replace(path)
    print(f"Top 8 summary: {canonical(manifest)}", flush=True)
