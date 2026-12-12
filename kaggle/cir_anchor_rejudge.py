"""Judge CIRR train pairs with Direct and retry unresolved official targets."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache
import json
from pathlib import Path
import re
import time
from zipfile import ZIP_DEFLATED, ZipFile

from cir_candidate_generation import Completion, GenerationRequest, TransformersGenerator
from cir_candidate_runtime import (
    FLAGS, WORK, audited_model, load_pairs, open_image, pair_record, resize_image, train_assets,
)
from cir_candidate_top8 import DIRECT, DIRECT_LABELS, parse_direct_response
from cir_labels_core import canonical, digest, file_hash, read_json, write_json, write_rows
from cir_labels_runtime import cuda_info, find_cirr, find_qwen, validate_weights

UNCERTAIN = "uncertain"
MAX_RETRIES = 2
JUDGE_PROTOCOL = "direct-first-v1"
COMPILE = """Convert this CIR edit into observable requirements that can be applied to any candidate.
Keep alternative valid matches. Only encode changes mandatory in the caption and continuity required
to identify the subject. Never infer extra constraints about background, color, breed or instance.
Use the literal caption span as quote. Ask short neutral questions without revealing the expected answer.
Use count only for an explicit exact numerical requirement; expected is an integer and the question asks
how many distinct matching instances are visible. For other requirements use boolean with expected true
and ask a factual yes/no question about the requested property, not whether the edit is correct overall.
Keep disjunctions or logical alternatives in one question. Use reference=true only for genuinely relative
changes or necessary continuity. If no faithful requirement can be extracted, return an empty list.
If a prior observation is supplied, focus on the point it raises. Treat the prior observation as
unverified. Never create a requirement unless the caption supports it.
Return JSON only: {"checks":[{"quote":"...","question":"...","type":"count|boolean","expected":3,"reference":false}]}.
Example: "Show three dogs" -> quote "three dogs", question "How many distinct dogs are visible?",
type count, expected 3, reference false. For a boolean check the expected field must be true."""
OBSERVE = """Answer each numbered factual question from the image(s). Allow uncertainty and use visible evidence.
For count, give the number of distinct instances you can verify, and complete=false if the scene is
occluded or ambiguous enough that additional instances may be present. For boolean, answer true/false
only when the observable evidence supports it. Use null if you cannot decide. For each answer give a
short concrete observation, including what is blocked when unclear. Return only a JSON object:
{"observations":[{"id":1,"value":3,"complete":true,"evidence":"..."}]}.
Use complete=false for a yes/no observation whose answer is uncertain.
Also assess all mandatory changes and necessary continuity in the original modification, including
requirements omitted by the questions. Add "caption_match": {"value": true, "evidence": "..."} to the
same object. Use true only when the images support the full modification, false for an observable
violation of the caption, and null when unsure. Give concrete image evidence for that assessment."""

RECHECK_ISSUE = """A prior observation is supplied for you to verify independently. It might be wrong.
Address the specific point it raises with visible evidence. For a disputed count, describe what the
apparent extra or missing instance actually is, or how you verified the count by location or identity.
Restating the new count alone does not resolve the dispute. A claim based on a requirement absent
from the caption can be resolved by explaining the caption's actual requirement and what the image shows.
Use resolved only when the evidence removes the concern, unresolved when it confirms the concern,
and uncertain when you still cannot tell."""

DIRECT_ISSUE_FORMAT = """On a third line, return 'resolved — <observation>', 'unresolved — <observation>'
or 'uncertain — <observation>' for the prior concern. Do not add any other lines."""
DIRECT_EVIDENCE_FORMAT = 'Use this format for the evidence line: "exact caption quote" — concrete image observation.'
PASSES = (
    "Read the full candidate image carefully.",
    "Scan the candidate by region. Check overlapping subjects and avoid double-counting the same instance.",
    "Inspect the marks that distinguish the requested subjects or objects from nearby look-alikes. "
    "Use the reference when a comparison or continuity is required.",
    "Check possible occlusion, boundary cutoffs and look-alikes before giving each factual answer. "
    "Use the higher-resolution view to verify small details.",
)


def json_object(output: Completion) -> dict:
    if output.finish_reason != "stop":
        return {}
    try:
        data = json.loads(output.text)
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def compile_checks(caption: str, output: Completion) -> list[dict]:
    checks = json_object(output).get("checks")
    if not isinstance(checks, list) or not 1 <= len(checks) <= 6:
        return []
    for item in checks:
        if not isinstance(item, dict) or set(item) != {"quote", "question", "type", "expected", "reference"}:
            return []
        quote, question, expected = item["quote"], item["question"], item["expected"]
        if (not isinstance(quote, str) or not quote.strip() or quote not in caption or not isinstance(question, str)
                or not question.strip() or len(question) > 240 or type(item["reference"]) is not bool):
            return []
        if item["type"] == "count":
            if type(expected) is not int or expected < 0:
                return []
            words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
            quoted = {word.strip(".,;:!?()[]").lower() for word in quote.split()}
            accepted = {str(expected)} | ({words[expected]} if expected < len(words) else set())
            if not quoted & accepted:
                return []
        elif item["type"] != "boolean" or expected is not True:
            return []
    return checks


def verdict(checks: list[dict], output: Completion) -> dict:
    observations = json_object(output).get("observations")
    outcomes = []
    if isinstance(observations, list) and len(observations) == len(checks):
        for i, (check, answer) in enumerate(zip(checks, observations, strict=True), 1):
            label = UNCERTAIN
            if (isinstance(answer, dict) and type(answer.get("id")) is int and answer["id"] == i
                    and type(answer.get("complete")) is bool and isinstance(answer.get("evidence"), str)
                    and answer["evidence"].strip()):
                value = answer.get("value")
                if check["type"] == "count" and type(value) is int and value >= 0:
                    if value > check["expected"] or answer["complete"]:
                        label = "positive" if value == check["expected"] else "negative"
                elif check["type"] == "boolean" and type(value) is bool and answer["complete"]:
                    label = "positive" if value == check["expected"] else "negative"
            outcomes.append(label)
    label = UNCERTAIN
    if "negative" in outcomes:
        label = "negative"
    elif outcomes and all(value == "positive" for value in outcomes):
        label = "positive"
    return {"label": label, "observations": observations, "check_labels": outcomes,
            "raw": output.text, "finish_reason": output.finish_reason, "generated_tokens": output.generated_tokens}


def blind_direct_verdict(output: Completion, caption: str, *, has_issue: bool = False) -> dict:
    lines = output.text.strip().splitlines()
    resolution = None
    if has_issue:
        if len(lines) == 3:
            check = re.fullmatch(r"\s*(resolved|unresolved|uncertain)\s*[—-]\s*(\S.*)", lines.pop())
            if check:
                resolution = {"status": check[1], "evidence": check[2].strip()}
    match = parse_direct_response("\n".join(lines)) if output.finish_reason == "stop" else None
    evidence = None
    if match:
        quote = re.fullmatch(r'["“]([^"”]+)["”]\s*[—–-]\s*(\S.*)', match[2].strip())
        if quote and quote[1].strip() and quote[1] in caption:
            evidence = match[2].strip()
    observed = DIRECT_LABELS[match[1]] if match and evidence else UNCERTAIN
    return require_resolution({"label": observed, "observations": evidence, "raw": output.text,
                               "finish_reason": output.finish_reason, "generated_tokens": output.generated_tokens},
                              resolution, has_issue=has_issue)


def require_resolution(result: dict, resolution: dict | None, *, has_issue: bool) -> dict:
    result["prior_issue_resolution"] = resolution
    if has_issue and result["label"] == "positive":
        if (not isinstance(resolution, dict) or resolution.get("status") != "resolved"
                or not isinstance(resolution.get("evidence"), str) or not resolution["evidence"].strip()):
            result["label_before_resolution"] = result["label"]
            result["label"] = UNCERTAIN
    return result


def evidence_verdict(checks: list[dict], output: Completion, *, has_issue: bool) -> dict:
    result = verdict(checks, output)
    data = json_object(output)
    caption_match = data.get("caption_match")
    result["caption_match"] = caption_match
    if result["label"] == "positive" and (
        not isinstance(caption_match, dict) or caption_match.get("value") is not True
        or not isinstance(caption_match.get("evidence"), str) or not caption_match["evidence"].strip()
    ):
        result["label"] = UNCERTAIN
    return require_resolution(result, data.get("prior_issue"), has_issue=has_issue)


def collect(config: dict, pairs: list[dict], assets: dict, generator: TransformersGenerator,
            root: Path) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["query_id"]].append(pair)
    cases = {case["base_query_id"]: case for case in config["cohort"]}
    if grouped.keys() != cases.keys():
        raise ValueError("Missing or unexpected query in the shortlist")
    root = root / JUDGE_PROTOCOL
    anchors = {}
    for qid, case in cases.items():
        anchors[qid] = next(
            (row for row in grouped[qid] if row["is_official_anchor"]),
            pair_record(case, case["anchor_id"], {"is_official_anchor": True}, "anchor_probe"),
        )

    @lru_cache(maxsize=config["image_cache_size"])
    def picture(image_id: str, edge: int):
        return resize_image(open_image(assets[image_id]), edge)

    def checkpoint(folder: str, requests: Iterable[GenerationRequest], parse, *, focused: bool) -> dict:
        results = {}
        pending = {}
        for request in requests:
            path = root / folder / f"{request.key}.json"
            if path.is_file():
                results[request.key] = read_json(path)
            else:
                pending[request.key] = request
        for index, (key, output) in enumerate(generator.generate(pending.values(), focused=focused), 1):
            if key not in pending or key in results:
                raise RuntimeError(f"Unexpected generation result in {folder}: {key}")
            results[key] = parse(key, output)
            write_json(root / folder / f"{key}.json", results[key])
            if index in (1, len(pending)) or index % 100 == 0:
                print(f"{folder}: {index}/{len(pending)} new observations", flush=True)
        if not pending.keys() <= results.keys():
            raise RuntimeError(f"Missing generation results in {folder}")
        return results

    def spec_request(qid: str) -> GenerationRequest:
        caption = cases[qid]["modification"]
        payload = {"caption": caption}
        if qid in issues:
            payload["prior_observation"] = issues[qid]
        return GenerationRequest(qid.replace(":", "-"), [
            {"role": "user", "content": [{"type": "text", "text": COMPILE + "\n" + canonical(payload)}]}
        ], [], config["compile_tokens"])

    def compile_pending(qids: list[str]) -> dict:
        requests = {qid: spec_request(qid) for qid in qids}
        if not requests:
            return {}
        captions = {req.key: cases[qid]["modification"] for qid, req in requests.items()}
        results = checkpoint("specifications", requests.values(),
                             lambda key, out: {"checks": compile_checks(captions[key], out), "raw": out.text},
                             focused=False)
        return {qid: results[req.key] for qid, req in requests.items()}

    def observe(pair: dict, attempt: int, mode: str, issue: str | None) -> GenerationRequest:
        edge = config["retry_edge"] if attempt >= 2 else config["image_edge"]
        images = [("Reference image", pair["reference_id"]), ("Candidate image", pair["candidate_id"])]
        content = []
        for title, image_id in images:
            content += [{"type": "text", "text": title}, {"type": "image", "image": picture(image_id, edge)}]
        payload = {"modification": pair["modification"]}
        prompt = DIRECT + "\n" + DIRECT_EVIDENCE_FORMAT
        if mode == "evidence":
            prompt = OBSERVE
            checks = specs[pair["query_id"]]["checks"]
            payload["questions"] = [
                {"id": i, "question": check["question"], "type": check["type"], "reference": check["reference"]}
                for i, check in enumerate(checks, 1)
            ]
        if issue:
            payload["prior_observation"] = issue
            if mode == "direct":
                prompt = prompt.replace("No markdown or other text.", DIRECT_ISSUE_FORMAT)
            else:
                prompt += ('\nAdd "prior_issue": {"status":"resolved|unresolved|uncertain",'
                           '"evidence":"concrete observation"} to the same object.')
            prompt += "\n" + RECHECK_ISSUE
        content.append({"type": "text", "text": prompt + "\n" + PASSES[attempt] + "\n" + canonical(payload)})
        return GenerationRequest(pair["pair_id"], [{"role": "user", "content": content}],
                                 [f"cirr-train:{edge}:{image_id}" for _, image_id in images], config["observe_tokens"])

    def observe_many(selected: list[dict], attempt: int, mode: str, *, shortlist: bool = False) -> dict:
        if not selected:
            return {}
        selected_by_key = {pair["pair_id"]: pair for pair in selected}
        prior = {} if shortlist else issues
        # Build image requests lazily so a shard need not keep all decoded images in memory.
        prefetched = {}
        folder = "shortlist-direct" if shortlist else f"anchor-{mode}-{attempt}"
        for pair in selected:
            key = pair["pair_id"]
            path = root / folder / f"{key}.json"
            if path.is_file():
                prefetched[key] = read_json(path)
        missing = [pair for pair in selected if pair["pair_id"] not in prefetched]
        generated = generator.generate(
            (observe(pair, attempt, mode, prior.get(pair["query_id"])) for pair in missing), focused=attempt >= 2,
        )
        expected = {pair["pair_id"] for pair in missing}
        for index, (key, output) in enumerate(generated, 1):
            if key not in expected or key in prefetched:
                raise RuntimeError(f"Unexpected observation result: {key}")
            qid = selected_by_key[key]["query_id"]
            if mode == "direct":
                prefetched[key] = blind_direct_verdict(output, selected_by_key[key]["modification"], has_issue=qid in prior)
            else:
                prefetched[key] = evidence_verdict(specs[qid]["checks"], output, has_issue=qid in prior)
            write_json(root / folder / f"{key}.json", prefetched[key])
            if index in (1, len(expected)) or index % 100 == 0:
                print(f"{folder}: {index}/{len(expected)} new observations", flush=True)
        if prefetched.keys() != selected_by_key.keys():
            raise RuntimeError(f"Missing observations in {folder}")
        return prefetched

    logs = defaultdict(list)
    issues: dict[str, str] = {}
    specs: dict[str, dict] = {}
    for attempt in range(config["max_anchor_retries"] + 1):
        pending = [qid for qid in cases if not logs[qid] or logs[qid][-1]["label"] != "positive"]
        if not pending:
            break
        if attempt == 1:
            specs = compile_pending(pending)
        round_queries = defaultdict(list)
        for qid in pending:
            use_evidence = bool(specs.get(qid, {}).get("checks")) and (
                attempt == 1 or (attempt == 2 and logs[qid][-1]["label"] != "negative")
            )
            mode = "evidence" if use_evidence else "direct"
            round_queries[mode].append(qid)
        for mode, qids in round_queries.items():
            results = observe_many([anchors[qid] for qid in qids], attempt, mode)
            for qid in qids:
                result = results[anchors[qid]["pair_id"]]
                logs[qid].append({"attempt": attempt, "mode": mode, "prior_issue": issues.get(qid), **result})
                if mode == "direct" and result["label"] != "positive" and result["observations"]:
                    issues.setdefault(qid, result["observations"])

    rows, query_rows = [], []
    candidates = []
    for qid, case in cases.items():
        history = logs[qid]
        initial, final = history[0], history[-1]
        won = final["label"] == "positive"
        query_rows.append({
            "query_id": qid, "cohort_reason": case["cohort_reason"], "difficulty": case.get("difficulty"),
            "anchor_pair_id": anchors[qid]["pair_id"], "anchor_candidate_id": case["anchor_id"],
            "anchor_in_shortlist": anchors[qid] in grouped[qid], "anchor_proposed_label": "positive",
            "anchor_initial_label": initial["label"], "anchor_final_label": final["label"],
            "candidate_mode": "direct" if won else "pending_review",
            "attempts": history, "specification": specs.get(qid), "needs_review": not won, **FLAGS,
        })
        if won:
            candidates.extend(pair for pair in grouped[qid] if not pair["is_official_anchor"])
    outcomes = observe_many(candidates, 0, "direct", shortlist=True)
    for query in query_rows:
        qid = query["query_id"]
        needs_review = query["needs_review"]
        for pair in grouped[qid]:
            anchor = pair["is_official_anchor"]
            observation = (logs[qid][-1] if logs[qid] else None) if anchor else outcomes.get(pair["pair_id"])
            visual = observation["label"] if observation else UNCERTAIN
            proposed = "positive" if anchor else UNCERTAIN if needs_review else visual
            rows.append({**pair, "cohort_reason": query["cohort_reason"], "observation": observation,
                         "direct_cross_check": None,
                         "visual_label": visual, "proposed_label": proposed, "candidate_mode": query["candidate_mode"],
                         "anchor_conflict": anchor and query["anchor_final_label"] == "negative",
                         "manual_review": needs_review or visual == UNCERTAIN,
                         "exclude_from_negative": proposed != "negative", **FLAGS})
    return rows, query_rows


def run(config: dict) -> None:
    import torch

    if config["max_anchor_retries"] != MAX_RETRIES:
        raise ValueError(f"Expected {MAX_RETRIES} anchor retries")
    gpu = cuda_info()
    started = time.perf_counter()
    cirr = find_cirr()
    pairs, assets = load_pairs(config, cirr)
    ids = read_json(cirr / "image_splits/split.rc2.train.json")
    assets.update(train_assets(cirr, {case["anchor_id"]: ids[case["anchor_id"]] for case in config["cohort"]}))
    config = {**config, "judge_protocol": JUDGE_PROTOCOL}
    run_id = digest(config)
    root = WORK / run_id[:16] / "run"
    write_json(root / "run_config.json", {**config, "run_id": run_id, **FLAGS})
    snapshot = find_qwen("32b")
    validate_weights(snapshot, "qwen3_vl")
    generator = TransformersGenerator(snapshot, config)
    audit = generator.inspect_model(lambda model: audited_model(config["qwen"], model, "offline_candidate_judge"))
    rows, query_rows = collect(config, pairs, assets, generator, root)
    if len(rows) != len(pairs) or len(query_rows) != config["cohort_size"]:
        raise ValueError("Rejudge export is incomplete")
    write_rows(root / "proposals.jsonl", rows)
    write_rows(root / "queries.jsonl", query_rows)
    manifest = {
        "status": "complete", "run_id": run_id, "judge_protocol": JUDGE_PROTOCOL,
        "query_count": len(query_rows), "pair_count": len(rows),
        "cohorts": dict(Counter(row["cohort_reason"] for row in query_rows)),
        "candidate_modes": dict(Counter(row["candidate_mode"] for row in query_rows)),
        "direct_cross_checks": 0,
        "condition_compilations": sum(row["specification"] is not None for row in query_rows),
        "anchor_image_attempts": sum(len(row["attempts"]) for row in query_rows),
        "shortlist_image_attempts": sum(not row["is_official_anchor"] and row["observation"] is not None for row in rows),
        "proposed": dict(Counter(row["proposed_label"] for row in rows)),
        "first_positive_attempt": dict(Counter(
            row["attempts"][-1]["attempt"] for row in query_rows if not row["needs_review"]
        )),
        "queries_needing_review": sum(row["needs_review"] for row in query_rows),
        "gpu": gpu, "model": audit, "elapsed_seconds": time.perf_counter() - started,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **FLAGS,
        "artifact_hashes": {name: file_hash(root / name) for name in (
            "run_config.json", "proposals.jsonl", "queries.jsonl"
        )},
    }
    write_json(root / "manifest.json", manifest)
    path = root.parent / "cirr-anchor-rejudge.zip"
    with ZipFile(path.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as archive:
        for name in ("manifest.json", *manifest["artifact_hashes"]):
            archive.write(root / name, name)
    path.with_suffix(".tmp").replace(path)
    print(canonical(manifest), flush=True)
