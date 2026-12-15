"""Import train and validation queries for the MERIT shoe target category."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

from import_merit_cir import (
    REVISION, DatasetSplitGuard, Row, cached_asset, download_assets, fetch_assets,
    index, make_bundle, materialize, read_rows, write_json,
)


QUERY_COUNTS = {"train": 150, "val": 30}
CANDIDATE_COUNTS = {"train": 180, "val": 40}
DATA_ROOT = Path("data/external_cir")


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def select_candidates(annotation: Path, release_split: str, count: int, blocked_ids: set[str]) -> list[Row]:
    results = []
    references = set()
    targets = set()
    for row in read_rows(annotation, release_split, ("shoes",))["shoes"]:
        reference_key = tuple(sorted(row.references))
        if row.image_ids & blocked_ids or reference_key in references or targets.intersection(row.positives):
            continue
        results.append(row)
        references.add(reference_key)
        targets.update(row.positives)
        if len(results) == count:
            return results
    raise RuntimeError(f"Expected {count} eligible shoe-target candidates, found {len(results)}")


def select_verified(candidates: list[Row], complete: set[str], count: int,
                    plan_path: Path, release_split: str) -> list[Row]:
    retained = [row for row in candidates if row.image_ids <= complete]
    if plan_path.is_file():
        locked = load(plan_path)[release_split]
        locked_ids = {query["query_id"] for query in locked["queries"]}
        chosen = [row for row in retained if f"merit:{row.split}:{row.released_id}" in locked_ids]
        current = json.loads(json.dumps(make_bundle(chosen)))
        labels_match = len(locked["queries"]) == len(chosen) and all(
            all(saved.get(key) == value for key, value in query.items())
            for saved, query in zip(locked["queries"], current["queries"], strict=True)
        )
        if (len(chosen) != count or not labels_match or locked["needed_ids"] != current["needed_ids"]
                or locked["gallery_ids"] != current["gallery_ids"]):
            raise RuntimeError(f"The locked MERIT shoes {release_split} cohort could not be reproduced.")
        return chosen
    if len(retained) < count:
        raise RuntimeError(f"Expected {count} complete MERIT shoes {release_split} queries, found {len(retained)}.")
    return retained[:count]


def run_split(sources: Path, base: Path, output: Path, split: str, workers: int, index_workers: int) -> None:
    if output.resolve().is_relative_to(base.resolve()) or base.resolve().is_relative_to(output.resolve()):
        raise ValueError("Use a separate output directory for the MERIT shoes add-on.")
    started = perf_counter()
    DatasetSplitGuard.assert_trainable("MERIT shoes", sources)
    release_split = "train" if split == "train" else "test"
    metadata = output if split == "train" else output / "val"
    other_split = "val" if split == "train" else "train"

    base_plan = load(base / "selection_plan.json")
    holdout = load(base / "test_images.json")
    base_images = load(base / "train_images.json")
    if base_plan["revision"] != REVISION or holdout.keys() != set(base_plan["test"]["needed_ids"]):
        raise RuntimeError("The base MERIT release or holdout manifest does not match its selection plan.")
    if any(not (base / image["path"]).is_file() for image in (*holdout.values(), *base_images.values())):
        raise RuntimeError("The base MERIT sample must have all manifest image files.")
    peer_path = output / f"{other_split}_images.json"
    peer_images = load(peer_path) if peer_path.is_file() else {}
    if split == "val" and not peer_images:
        raise RuntimeError("Import the MERIT shoes train split before exporting validation.")
    base_exclusions = set(base_plan["train"]["needed_ids"]) | holdout.keys() | base_images.keys()
    blocked_pixels = {image["pixel_sha256"] for image in (*holdout.values(), *base_images.values(), *peer_images.values())}
    candidates = select_candidates(sources / f"queries-{release_split}.json", release_split,
                                   CANDIDATE_COUNTS[split], base_exclusions)
    plan = {**base_plan, release_split: make_bundle(candidates)}
    if split == "train":
        DatasetSplitGuard.assert_no_eval_overlap("MERIT shoes", plan[release_split]["needed_ids"])
    metadata.mkdir(parents=True, exist_ok=True)
    write_json(metadata / "candidate_plan.json", plan)
    needed = set(plan[release_split]["needed_ids"])
    print(f"MERIT shoes {split}: {len(candidates)} candidates, {len(needed)} image IDs", flush=True)

    positions_file = metadata / "positions.json"
    if split == "train" and not positions_file.is_file():
        write_json(positions_file, {"test": load(base / "positions.json")["test"]})
    locations = load(positions_file) if positions_file.is_file() else {}
    saved = locations.get(release_split, {})
    if saved.get("positions", {}).keys() != needed or saved.get("missing"):
        index_splits = ("test", "train") if split == "train" else ("test",)
        locations = index(metadata, plan, index_workers, splits=index_splits)
    positions = locations[release_split]["positions"]
    cache = output / "image_cache" / release_split
    failures = download_assets(release_split, positions, cache, workers)
    if failures:
        print(f"MERIT shoes {split}: retrying {len(failures)} failed image IDs individually", flush=True)
        with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
            tasks = [pool.submit(fetch_assets, release_split, {i: positions[i]}, cache) for i in failures]
            failures = {image_id: error for task in tasks for image_id, error in task.result().items()}
    failures.update(dict.fromkeys(locations[release_split]["missing"], "ID absent from the released product split"))
    assets = {image_id: asset for image_id in positions if (asset := cached_asset(cache, image_id)) is not None}
    blocked = {image_id for image_id, asset in assets.items() if asset["pixel_sha256"] in blocked_pixels}
    complete = assets.keys() - blocked - peer_images.keys()
    write_json(metadata / "candidate_summary.json", {
        "candidate_queries": len(candidates), "eligible_queries": sum(row.image_ids <= complete for row in candidates),
        "downloaded_ids": len(assets), "unavailable_ids": failures,
        "duplicate_image_ids": sorted(blocked | (assets.keys() & peer_images.keys())),
    })

    plan_path = metadata / "selection_plan.json"
    plan[release_split] = make_bundle(select_verified(candidates, complete, QUERY_COUNTS[split], plan_path, release_split))
    selected_ids = set(plan[release_split]["needed_ids"])
    selected_locations = {release_split: {"positions": {i: positions[i] for i in sorted(selected_ids)}, "missing": []}}
    if split == "train":
        DatasetSplitGuard.assert_no_eval_overlap("MERIT shoes", selected_ids)
    materialize(output, plan, selected_locations, release_split, workers, holdout_root=base, output_split=split)
    write_json(plan_path, plan)
    write_json(metadata / "run_config.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "revision": REVISION, "release_split": release_split, "output_split": split,
        "workers": workers, "index_workers": index_workers, "device": "cpu",
        "base_plan_sha256": sha256((base / "selection_plan.json").read_bytes()).hexdigest(),
        "selection_plan_sha256": sha256(plan_path.read_bytes()).hexdigest(),
        "elapsed_sec": round(perf_counter() - started, 2), "valid_for_submission": False,
        "purpose": "external research dataset preparation",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=DATA_ROOT / "sources" / "merit")
    parser.add_argument("--base", type=Path, default=DATA_ROOT / "merit")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "merit_shoes")
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--index-workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1 or args.index_workers < 1:
        parser.error("worker counts must be positive")
    for split in ("train", "val") if args.split == "all" else (args.split,):
        run_split(args.sources, args.base, args.output, split, args.workers, args.index_workers)
