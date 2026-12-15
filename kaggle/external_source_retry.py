"""Build private retry-only notebooks from verified v1 ZIPs, or replay downloaded outputs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from build_external_source import DEST, ENTRY, ROOT, read_bundle, require, write_bundle
from cir_labels_core import digest, file_hash, read_json, write_json
from collect_external_source import read_checked, verify
from external_source_audit import evaluate_all
from external_source_conditions import FLAGS, verdict
from external_source_runtime import PROMPT, RECHECK, RECHECK_RULES, check_retry, jobs, restore

OUTPUT = DEST.parent / "source32-retry-v2"
MERIT_OUTPUT = DEST.parent / "source32-retry-merit"


def build(shard: dict) -> dict:
    parent = DEST / shard["id"]
    data = verify(shard)
    owner, slug = shard["id"].split("/")
    bundle = read_bundle(parent / (slug + ".ipynb"), shard["sha256"])
    slug = slug.replace("source-32b", "retry-32b")
    ref = owner + "/" + slug
    folder = OUTPUT / ref
    require(not any((folder / name).exists() for name in ("receipt.json", "attempt.json", "output")),
            "Already launched or collected " + ref)
    modules = bundle["modules"]
    for name in ("external_source_audit.py", "external_source_conditions.py", "external_source_runtime.py"):
        modules[name] = (ROOT / "kaggle" / name).read_text(encoding="utf8")
        compile(modules[name], name, "exec")
    fields = ("pair_id", "query_id", "stage", "text", "finish_reason", "edge")
    history = [{k: r[k] for k in fields} for r in data["checkpoint.jsonl"]]
    config = dict(bundle["config"], notebook=ref, schema_version=2, history="parent_zip", history_sha256=digest(history),
                  parent_run_id=shard["run_id"], parent_zip_sha256=data["receipt"]["zip_sha256"],
                  resolutions=[672, 896], prompt_hash=digest(PROMPT + RECHECK_RULES),
                  preprocessing_sha256=digest(modules["external_source_conditions.py"]),
                  quota_sec=None, account_budget_sec=None)
    records = restore(config, parent / "output/external-source.zip")
    labels, _ = evaluate_all(config, records)
    first = jobs(config, records, RECHECK[0], labels)
    reasons = Counter(reason for j in first for reason in j["reasons"])
    repaired = sum(not old["valid"] and records[old["pair_id"], old["stage"]]["valid"]
                   for old in data["checkpoint.jsonl"])
    write_bundle(folder, owner, slug, "External CIR Retry 32B " + slug[-2:], config, modules, entry=ENTRY)
    meta = read_json(folder / "kernel-metadata.json")
    meta["dataset_sources"] = [shard["dataset"]]
    meta["kernel_sources"] = [shard["id"]]
    write_json(folder / "kernel-metadata.json", meta)
    notebook = folder / meta["code_file"]
    checksum = file_hash(notebook)
    locked = read_bundle(notebook, checksum)["config"]
    require(locked == dict(config, implementation=digest([modules, ENTRY])), "Notebook round trip")
    return dict(id=ref, sha256=checksum, run_id=digest(locked), parent=shard["id"],
                parent_zip_sha256=config["parent_zip_sha256"], pairs=len(labels), repaired_calls=repaired,
                first_round=len(first), reasons=dict(reasons), timeout=config["budget_sec"], **FLAGS)


def replay(config: dict, data: dict, parent_zip: Path | None = None) -> None:
    """Verify the exact parent, routing decisions and each fresh observation before using labels."""
    manifest = data["manifest.json"]
    require(manifest["run_id"] == digest(config) and manifest["notebook"] == config["notebook"]
            and all(manifest[k] is v for k, v in FLAGS.items()), "Retry run lock")
    records = restore(config, parent_zip)
    calls = data["checkpoint.jsonl"]
    require(calls[:len(records)] == list(records.values()), "Parent checkpoint changed")
    fresh = calls[len(records):]
    stats = data["runtime_statistics.json"]
    for stage in RECHECK:
        labels, _ = evaluate_all(config, records)
        pending = {j["pid"]: j for j in jobs(config, records, stage, labels)}
        require(stats["scheduled"][stage] == len(pending), "Unexpected retry count")
        for r in fresh:
            if r["stage"] != stage:
                continue
            pid = r["pair_id"]
            require(pid in pending, "Unscheduled or duplicate retry")
            job = pending.pop(pid)
            q = config["queries"][job["key"]]
            check = check_retry(config, q, r["text"], r["finish_reason"])
            label = verdict(q, check["evidence"])["label"] if check["valid"] else None
            require(r["edge"] == job["edge"] and r["query_id"] == job["key"]
                    and r["retry_reasons"] == job["reasons"] and r["prompt_sha256"] == digest(job["text"])
                    and all(r[k] == v for k, v in check.items()) and r["label"] == label
                    and all(r[k] is v for k, v in FLAGS.items()), "Invalid retry evidence")
            records[pid, stage] = r
        require(list(pending) == stats["unprocessed"][stage], "Missing retry calls")
    labels, rel = evaluate_all(config, records)
    require(list(records.values()) == calls and labels == data["final_labels.jsonl"]
            and rel == data["query_reliability.jsonl"], "Retry replay differed")


def verification_inputs(original: dict, replacements: Path = MERIT_OUTPUT) -> tuple[Path, dict]:
    """Resolve the actual uploaded version, never a local-only replacement."""
    folder = replacements / original["id"]
    if (folder / "receipt.json").is_file():
        receipt = read_json(folder / "receipt.json")
        require(receipt["id"] == original["id"] and receipt["version"] == 2
                and receipt["original_run_id"] == original["run_id"]
                and receipt["parent_zip_sha256"] == original["parent_zip_sha256"]
                and receipt["parent"] == original["parent"], "Replacement receipt mismatch")
        return folder, receipt
    require(not (folder / "attempt.json").exists(), "Check unconfirmed replacement before replay")
    return OUTPUT / original["id"], original


def pinned_config(folder: Path, item: dict) -> dict:
    path = folder / (folder.name + ".ipynb")
    checksum = item["sha256"]
    if file_hash(path) != checksum:
        # Kaggle rewrites notebook metadata. Only use an independently pinned
        # pull that was checked against the original cells at upload time.
        verified = read_json(folder / "remote/verification.json")
        require(verified["code_equal"] is True and verified["local_sha256"] == checksum,
                "No matching remote snapshot")
        path = folder / "remote" / path.name
        checksum = verified["remote_sha256"]
    bundle = read_bundle(path, checksum)
    config = bundle["config"]
    require(config["implementation"] == digest([bundle["modules"], ENTRY])
            and config["notebook"] == item["id"] and digest(config) == item["run_id"],
            "Retry notebook lock")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    if parser.parse_args().mode == "build":
        plan = []
        for shard in read_json(DEST / "plan.json"):
            if not (DEST / shard["id"] / "output/external-source.zip").exists():
                print("Waiting for", shard["id"])
                continue
            plan.append(build(shard))
            print(plan[-1], flush=True)
        require(bool(plan), "No verified v1 ZIPs available")
        write_json(OUTPUT / "plan.json", plan)
    else:
        for original in read_json(OUTPUT / "plan.json"):
            folder, item = verification_inputs(original)
            path = folder / "output/external-retry.zip"
            config = pinned_config(folder, item)
            require(config["parent_zip_sha256"] == item["parent_zip_sha256"] ==
                    file_hash(DEST / item["parent"] / "output/external-source.zip"), "Parent lock")
            data = read_checked(path)
            replay(config, data, DEST / item["parent"] / "output/external-source.zip")
            print(item["id"], "verified", file_hash(path),
                  {k: len(v) for k, v in data["runtime_statistics.json"]["unprocessed"].items()})


if __name__ == "__main__":
    main()
