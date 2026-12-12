"""Build Thắng's private Kaggle notebook for the 245 capped direct calls."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from build_cir_candidate_judge import HISTORY, MINING_HASH, MODULES, QWEN, ROOT, SHARED, write_bundle
from cir_candidate_direct_rejudge import CAP_COUNTS, PAIR_COUNT, PREVIOUS_CAP, load_selection
from cir_candidate_runtime import FLAGS
from cir_candidate_top8 import DIRECT_TOKENS
from cir_labels_core import digest, file_hash, read_json

OUTPUT = HISTORY / "direct-rejudge-245"
ORIGINAL = HISTORY / "sources-top8-direct"
SLUG = "cirr-judge-32b-direct-rejudge-245"
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from cir_candidate_direct_rejudge import run
run(CONFIG)
"""


def locked_config() -> dict:
    prior, source_shards, provenance = {}, {}, {}
    for shard, expected in CAP_COUNTS.items():
        output = ORIGINAL / "verified-output" / shard / "v1"
        inventory = read_json(output / "download_inventory.json")
        manifest_path, = output.glob("cirr_candidate_judge/*/run/manifest.json")
        manifest = read_json(manifest_path)
        run = manifest_path.parent
        config = read_json(run / "run_config.json")
        cohort = read_json(ORIGINAL / shard.split("-")[0] / shard / "cohort.json")
        if (manifest["run_id"] != config["run_id"] or config["run_id"] != digest(
                {key: value for key, value in config.items() if key != "run_id"})
                or config["cohort"] != cohort["queries"] or config["mining_sha256"] != MINING_HASH
                or config["qwen"] != QWEN or config["direct_tokens"] != PREVIOUS_CAP
                or any(manifest.get(key) is not value for key, value in FLAGS.items())):
            raise ValueError(f"Unexpected provenance for source run {shard}")
        direct_paths = sorted((run / "direct").glob("*.json"))
        names = {path.relative_to(output).as_posix() for path in direct_paths}
        recorded = {name for name in inventory["remote_files"] if "/direct/" in name}
        direct_count = manifest["direct_due_to_error"] + manifest["direct_due_to_uncertain"]
        if names != recorded or len(names) != direct_count:
            raise ValueError(f"Incomplete direct checkpoint inventory for {shard}")
        selected = {}
        for path in direct_paths:
            if path.stat().st_size != inventory["remote_files"][path.relative_to(output).as_posix()]:
                raise ValueError(f"Wrong checkpoint size for {path}")
            row = read_json(path)
            pid = row["pair_id"]
            if path.stem != pid:
                raise ValueError(f"Wrong checkpoint ID for {path}")
            if row["finish_reason"] == "length":
                if row["generated_tokens"] != PREVIOUS_CAP or pid in prior:
                    raise ValueError(f"Unexpected capped checkpoint {pid}")
                selected[pid] = {"shard": shard, "checkpoint_sha256": file_hash(path), "direct": row}
        if len(selected) != expected:
            raise ValueError(f"Expected {expected} capped calls from {shard}, found {len(selected)}")
        prior.update(selected)
        source_shards[shard] = {key: config[key] for key in ("cohort", "cohort_size", "source_hashes")}
        provenance[shard] = {"run_id": config["run_id"], "kernel": inventory["kernel"],
                             "manifest_sha256": file_hash(manifest_path)}

    if len(prior) != PAIR_COUNT:
        raise ValueError(f"Expected {PAIR_COUNT} distinct capped pairs")
    return {"prior_by_pair": prior, "source_shards": source_shards, "source_runs": provenance,
            "selection_sha256": digest(sorted(prior)), "qwen": QWEN, "backend": "transformers",
            "main_batch_size": 8, "image_edge": 672, "direct_tokens": DIRECT_TOKENS,
            "image_cache_size": 128, "retry_oom": False,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
            **FLAGS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cirr", type=Path, default=ROOT / "data/CIRR")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    config = locked_config()
    pairs, _ = load_selection(config, args.cirr)
    names = (*MODULES, "cir_candidate_direct_rejudge.py")
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in names}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    write_bundle(args.output, "thngtrnnhquc", SLUG, "CIRR Judge 32B Direct Rejudge 245", config, modules, entry=ENTRY)
    print(f"Locked {len(pairs)} capped direct pairs: {config['selection_sha256']}")


if __name__ == "__main__":
    main()
