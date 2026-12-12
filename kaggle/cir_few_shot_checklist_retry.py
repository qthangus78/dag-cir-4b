"""Run the historical CIRR few-shot judge, then retry negative official anchors."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

from cir_candidate_generation import TransformersGenerator
from cir_candidate_runtime import FLAGS, WORK, JudgeCalls, audited_model, load_pairs, pair_record, rank_pairs, train_assets
from cir_candidate_sources import verify_sources
from cir_candidate_top8 import NEGATIVES, collect as collect_few_shot
from cir_labels_core import canonical, digest, file_hash, read_json, write_json, write_rows
from cir_labels_runtime import cuda_info, find_cirr, find_qwen, validate_weights


PROTOCOL = "few-shot-top8-then-negative-checklist-retry-v2"
UNCERTAIN = "uncertain"
ChecklistCollector = Callable[[dict, list[dict], dict, TransformersGenerator, Path], tuple[list[dict], list[dict]]]


def anchor_records(cohort: list[dict], pairs: list[dict]) -> dict[str, dict]:
    present = {pair["query_id"]: pair for pair in pairs if pair["is_official_anchor"]}
    return {
        case["base_query_id"]: present.get(case["base_query_id"])
        or pair_record(case, case["anchor_id"], {"selection_slot": 9}, "anchor_probe")
        for case in cohort
    }


def collect(config: dict, pairs: list[dict], assets: dict, generator: TransformersGenerator, root: Path,
            checklist_collect: ChecklistCollector) -> tuple[dict[str, list[dict]], dict]:
    cohort = config["cohort"]
    anchors = anchor_records(cohort, pairs)
    probes = [anchor for anchor in anchors.values() if anchor["selection"]["origin"] == "anchor_probe"]
    by_query = defaultdict(list)
    for pair in pairs:
        by_query[pair["query_id"]].append({**pair, "in_retrieval_top8": True})
    for probe in probes:
        by_query[probe["query_id"]].append({**probe, "in_retrieval_top8": False})
    initial_pairs = [pair for case in cohort for pair in by_query[case["base_query_id"]]]
    baseline, summary = collect_few_shot(JudgeCalls(generator, assets, config, root), initial_pairs)
    initial_rows = {row["pair_id"]: row for row in baseline}
    labels = {
        qid: initial_rows.get(anchor["pair_id"], {}).get("visual_label", UNCERTAIN)
        for qid, anchor in anchors.items()
    }
    selected = [case for case in cohort if labels[case["base_query_id"]] in NEGATIVES]
    selected_ids = {case["base_query_id"] for case in selected}

    retry_rows, retry_queries = [], []
    retry_seconds = 0.0
    if selected:
        retry_config = {**config, **config["checklist_retry"], "cohort": selected, "cohort_size": len(selected)}
        retry_pairs = [pair for pair in pairs if pair["query_id"] in selected_ids]
        baseline_oom = generator.retry_oom
        started = time.perf_counter()
        try:
            generator.retry_oom = retry_config["retry_oom"]
            retry_rows, retry_queries = checklist_collect(
                retry_config, retry_pairs, assets, generator, root / "checklist_retry",
            )
        finally:
            generator.retry_oom = baseline_oom
        retry_seconds = time.perf_counter() - started
        if (len(retry_rows) != len(retry_pairs)
                or {row["pair_id"] for row in retry_rows} != {pair["pair_id"] for pair in retry_pairs}
                or len(retry_queries) != len(selected)
                or {row["query_id"] for row in retry_queries} != selected_ids):
            raise RuntimeError("Checklist retry output differs from the selected queries and shortlist")

    retry_by_query = {row["query_id"]: row for row in retry_queries}
    retry_rows = [{**row, "in_retrieval_top8": True} for row in retry_rows]
    for probe in probes:
        qid = probe["query_id"]
        if qid not in retry_by_query:
            continue
        retry = retry_by_query[qid]
        if retry["anchor_pair_id"] != probe["pair_id"]:
            raise RuntimeError(f"Retry scored a different official target for {qid}")
        label = retry["anchor_final_label"]
        attempts = retry["attempts"]
        retry_rows.append({
            **probe, "in_retrieval_top8": False, "cohort_reason": retry["cohort_reason"],
            "observation": attempts[-1] if attempts else None, "visual_label": label,
            "proposed_label": "positive", "anchor_conflict": label in NEGATIVES,
            "manual_review": label != "positive", "exclude_from_negative": True, **FLAGS,
        })
    retry_rows.sort(key=lambda row: (row["query_id"], row["selection"]["selection_slot"]))

    queries = {}
    for qid, anchor in anchors.items():
        initial = initial_rows.get(anchor["pair_id"])
        retry = retry_by_query.get(qid)
        final_label = retry["anchor_final_label"] if retry else labels[qid]
        queries[qid] = {
            "query_id": qid, "anchor_pair_id": anchor["pair_id"], "anchor_candidate_id": anchor["candidate_id"],
            "anchor_in_shortlist": anchor["selection"]["origin"] == "shortlist",
            "anchor_review_slot": anchor["selection"]["selection_slot"],
            "review_candidate_count": len(by_query[qid]),
            "anchor_initial_label": labels[qid],
            "anchor_initial_route": ("direct_fallback" if initial["direct"] else "source_id") if initial else None,
            "anchor_final_label": final_label, "anchor_proposed_label": "positive",
            "checklist_retry_triggered": qid in selected_ids, "checklist_retry": retry,
            "needs_review": final_label != "positive", **FLAGS,
        }

    retried = {row["pair_id"]: row for row in retry_rows}
    proposals = []
    for pair in initial_pairs:
        pid, qid = pair["pair_id"], pair["query_id"]
        source = retried if qid in selected_ids else initial_rows
        query = queries[qid]
        visual = source.get(pid, {}).get("visual_label", UNCERTAIN)
        anchor = pair["is_official_anchor"]
        proposed = "positive" if anchor else UNCERTAIN if query["needs_review"] else visual
        proposals.append({
            **pair, "judge_stage": "checklist_retry" if qid in selected_ids else "few_shot_top8",
            "baseline_visual_label": initial_rows.get(pid, {}).get("visual_label", UNCERTAIN),
            "visual_label": visual, "proposed_label": proposed,
            "anchor_conflict": anchor and visual in NEGATIVES,
            "manual_review": query["needs_review"] or visual == UNCERTAIN,
            "exclude_from_negative": proposed not in NEGATIVES, **FLAGS,
        })
    files = {
        "baseline_proposals.jsonl": baseline, "checklist_retry_proposals.jsonl": retry_rows,
        "proposals.jsonl": proposals, "queries.jsonl": list(queries.values()),
        "ranking_proposals.jsonl": rank_pairs([row for row in proposals if row["in_retrieval_top8"]]),
    }
    metrics = {
        "query_count": len(queries), "shortlist_pair_count": len(pairs), "anchor_probe_count": len(probes),
        "review_pair_count": len(initial_pairs),
        "baseline": summary, "checklist_retry_query_count": len(selected),
        "checklist_retry_seconds": retry_seconds,
        "anchor_initial_labels": dict(Counter(query["anchor_initial_label"] for query in queries.values())),
        "anchor_final_labels": dict(Counter(query["anchor_final_label"] for query in queries.values())),
        "checklist_retry_final_labels": dict(Counter(row["anchor_final_label"] for row in retry_queries)),
        "queries_needing_review": sum(query["needs_review"] for query in queries.values()),
        "proposed": dict(Counter(row["proposed_label"] for row in proposals)),
        "ranking_pairs": len(files["ranking_proposals.jsonl"]),
    }
    return files, metrics


def train_inputs(config: dict, cirr: Path) -> tuple[list[dict], dict]:
    pairs, assets = load_pairs(config, cirr)
    paths = read_json(cirr / "image_splits/split.rc2.train.json")
    assets.update(train_assets(cirr, {case["anchor_id"]: paths[case["anchor_id"]] for case in config["cohort"]}))
    return pairs, assets


def run(config: dict, *, load_inputs: Callable[[dict, Path], tuple[list[dict], dict]] = train_inputs) -> None:
    import torch
    import transformers

    from cir_checklist_retry_v1 import collect as checklist_collect

    started = time.perf_counter()
    if config["judge_protocol"] != PROTOCOL or config["direct_few_shot"] is not True:
        raise ValueError("Expected the historical few-shot judge with negative-only checklist retry")
    run_id = digest(config)
    root = WORK / run_id[:16] / "run"
    cirr = find_cirr()
    pairs, assets = load_inputs(config, cirr)
    anchors = anchor_records(config["cohort"], pairs)
    if anchors.keys() != config["judge_sources"].keys():
        raise ValueError("Source IDs do not cover the selected queries")
    for case in config["cohort"]:
        qid = case["base_query_id"]
        verify_sources(qid, case["modification"], config["judge_sources"][qid])
    write_json(root / "run_config.json", {**config, "run_id": run_id, **FLAGS})
    print(f"Validated {len(anchors)} queries, {len(pairs)} shortlist pairs and {len(assets)} image assets", flush=True)

    gpu = cuda_info()
    snapshot = find_qwen("32b")
    validate_weights(snapshot, "qwen3_vl")
    load_started = time.perf_counter()
    generator = TransformersGenerator(snapshot, config)
    load_seconds = time.perf_counter() - load_started
    model = generator.inspect_model(lambda instance: audited_model(config["qwen"], instance, "offline_candidate_judge"))
    files, metrics = collect(config, pairs, assets, generator, root, checklist_collect)
    provenance = {}
    if config.get("split") == "val":
        provenance = {"source": "cirr", "split": "val", "purpose": config["purpose"]}
        del files["ranking_proposals.jsonl"]
        positives = [
            {**row, "review_label": None} for row in files["proposals.jsonl"]
            if row["proposed_label"] == "positive" and not row["is_official_anchor"] and not row["manual_review"]
        ]
        files["supplemental_positive_proposals.jsonl"] = positives
        metrics["supplemental_positive_proposal_count"] = len(positives)
    for name, rows in files.items():
        write_rows(root / name, [{**row, **provenance} for row in rows] if provenance else rows)
    manifest = {
        **metrics, "status": "complete" if not metrics["baseline"]["incomplete_pair_ids"] else "incomplete",
        "judge_protocol": PROTOCOL, "run_id": run_id, "model": model, "gpu": gpu,
        "transformers": transformers.__version__, "qwen_load_seconds": load_seconds,
        "elapsed_seconds": time.perf_counter() - started, "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "artifact_hashes": {name: file_hash(root / name) for name in ("run_config.json", *files)},
        **provenance, **FLAGS,
    }
    write_json(root / "manifest.json", manifest)
    path = root.parent / f"cirr-few-shot-checklist-retry-{config['shard']}.zip"
    temporary = path.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("manifest.json", *manifest["artifact_hashes"]):
            archive.write(root / name, name)
    temporary.replace(path)
    print(canonical(manifest), flush=True)
