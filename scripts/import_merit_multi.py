"""Import multi-positive, multi-negative MERIT queries outside both frozen evaluation cohorts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.import_merit_cir import (
    REVISION, DatasetSplitGuard, Row, cached_asset, download_assets, fetch_assets,
    index, make_bundle, pixel_hash, publish, read_rows, write_json,
)


def select(rows: list[Row], held_ids: set[str], held_queries: set[int]) -> tuple[list[Row], dict]:
    groups: dict[tuple[tuple[str, ...], str], list[Row]] = defaultdict(list)
    blocked = []
    for row in rows:
        if min(len(set(row.positives)), len(set(row.negatives))) < 2:
            continue
        if row.released_id in held_queries or row.image_ids & held_ids:
            blocked.append(row.released_id)
            continue
        # Product numbers in the instruction refer to ordered reference positions.
        groups[row.references, row.caption].append(row)

    chosen = []
    duplicates = {}
    conflicts = []
    for group in groups.values():
        group.sort(key=lambda row: row.released_id)
        labels = {(frozenset(row.positives), frozenset(row.negatives)) for row in group}
        if len(labels) != 1 or set(group[0].positives) & set(group[0].negatives):
            conflicts.append([row.released_id for row in group])
            continue
        chosen.append(group[0])
        duplicates.update({row.released_id: group[0].released_id for row in group[1:]})
    chosen.sort(key=lambda row: row.released_id)
    return chosen, {
        "candidates": len(blocked) + sum(map(len, groups.values())),
        "blocked": sorted(blocked), "direct_holdout": sorted(held_queries.intersection(blocked)),
        "duplicates_to_kept": duplicates, "conflicts": conflicts,
        "queries": len(chosen), "references_per_query": dict(Counter(len(r.references) for r in chosen)),
        "positives": sum(len(r.positives) for r in chosen),
        "hard_negatives": sum(len(r.negatives) for r in chosen),
        "dual_role_ids": len({i for r in chosen for i in r.positives} & {i for r in chosen for i in r.negatives}),
    }


def load_cohorts(root: Path) -> tuple[set[str], set[str], set[int], list[dict]]:
    held_ids: set[str] = set()
    held_pixels: set[str] = set()
    held_queries: set[int] = set()
    old = []
    for name, split, count in (("merit", "test", 80), ("merit_shoes", "val", 30)):
        folder = root / name
        plan_root = folder if split == "test" else folder / "val"
        plan = json.loads((plan_root / "selection_plan.json").read_bytes())
        queries = json.loads((folder / f"{split}_queries.json").read_bytes())
        images = json.loads((folder / f"{split}_images.json").read_bytes())
        if (plan["revision"] != REVISION or len(queries) != count
                or images.keys() != set(plan["test"]["needed_ids"])
                or len(plan["test"]["queries"]) != count
                or any(q.get(k) != v for q, saved in zip(queries, plan["test"]["queries"], strict=True)
                       for k, v in saved.items())):
            raise ValueError(f"Unexpected MERIT evaluation cohort: {folder}")
        held_queries.update(row["released_query_id"] for row in queries)
        held_ids.update(images)
        paths = {folder / image["path"]: image["pixel_sha256"] for image in images.values()}
        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes = pool.map(lambda path: pixel_hash(path.read_bytes())[0], paths)
            for (path, expected), actual in zip(paths.items(), hashes, strict=True):
                if actual != expected:
                    raise ValueError(f"Changed MERIT evaluation image: {path}")
                held_pixels.add(actual)
        old.extend(json.loads((folder / "train_queries.json").read_bytes()))
    if len(held_queries) != 110:
        raise ValueError("MERIT evaluation query IDs must be unique")
    return held_ids, held_pixels, held_queries, old


def plan_import(root: Path) -> tuple[dict, set[str]]:
    output = root / "merit_multi"
    sources = root / "sources/merit"
    for path in (sources, root / "merit", root / "merit_shoes", output):
        DatasetSplitGuard.assert_trainable("MERIT multi", path)
    held_ids, held_pixels, held_queries, old = load_cohorts(root)
    annotation = sources / "queries-test.json"
    groups = read_rows(annotation, "test", categories=None)
    rows, audit = select([row for group in groups.values() for row in group], held_ids, held_queries)
    bundle = make_bundle(rows)
    gallery, needed = set(bundle["gallery_ids"]), set(bundle["needed_ids"])
    DatasetSplitGuard.assert_no_eval_overlap("MERIT multi", needed)
    old_gallery = {i for q in old for i in (*q["positive_ids"], *q["hard_negative_ids"])}
    old_refs = {i for q in old for i in q["reference_ids"]}
    combined = gallery | old_gallery
    audit.update({
        "gallery": len(gallery), "needed": len(needed), "reference_only": len(needed - gallery),
        "old_gallery": len(old_gallery), "shared_gallery": len(old_gallery & gallery),
        "promoted_references": len((old_refs - old_gallery) & gallery),
        "combined_gallery": len(combined), "combined_needed": len(needed | old_gallery | old_refs),
        "combined_reference_only": len((needed | old_refs) - combined),
    })
    plan = {"revision": REVISION, "annotation_sha256": sha256(annotation.read_bytes()).hexdigest(),
            "audit": audit, "test": bundle, "train": {"needed_ids": []}}
    write_json(output / "selection_plan.json", plan)
    print(json.dumps({**audit, "blocked": len(audit["blocked"]), "direct_holdout": len(audit["direct_holdout"])}),
          flush=True)
    return plan, held_pixels


def prepare_images(output: Path, plan: dict, held_pixels: set[str], workers: int, index_workers: int) -> None:
    saved = output / "positions.json"
    locations = json.loads(saved.read_bytes()).get("test", {}) if saved.is_file() else {}
    needed = set(plan["test"]["needed_ids"])
    if locations.get("positions", {}).keys() != needed or locations.get("missing"):
        locations = index(output, plan, index_workers, splits=("test",))["test"]
    positions = locations["positions"]
    cache = output / "image_cache/test"
    failures = download_assets("test", positions, cache, workers)
    if failures:
        with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
            tasks = [pool.submit(fetch_assets, "test", {i: positions[i]}, cache) for i in failures]
            failures = {i: error for task in tasks for i, error in task.result().items()}
    write_json(output / "download_failures.json", failures)
    if failures:
        raise RuntimeError(f"Retry the import to resume {len(failures)} unfinished MERIT downloads")

    def verify(i: str) -> dict:
        item = cached_asset(cache, i)
        if not item or item["source_shard"] != positions[i]["shard"] or item["offset"] != positions[i]["offset"]:
            raise ValueError(f"Invalid MERIT cache entry: {i}")
        if pixel_hash((cache / item["filename"]).read_bytes())[0] != item["pixel_sha256"]:
            raise ValueError(f"Changed MERIT cache image: {i}")
        return item

    with ThreadPoolExecutor(max_workers=workers) as pool:
        assets = dict(zip(positions, pool.map(verify, positions), strict=True))
    missing = dict.fromkeys(locations["missing"], "ID absent from the published test split")
    publish(output, "train", plan["test"], cache, assets, held_pixels, missing, require_multiple=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=Path("data/external_cir"))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--index-workers", type=int, default=24)
    args = parser.parse_args()
    if min(args.workers, args.index_workers) < 1:
        parser.error("worker counts must be positive")
    started = perf_counter()
    plan, held_pixels = plan_import(args.external)
    if not args.plan_only:
        prepare_images(args.external / "merit_multi", plan, held_pixels, args.workers, args.index_workers)
    print(f"Elapsed: {perf_counter() - started:.2f}s")
