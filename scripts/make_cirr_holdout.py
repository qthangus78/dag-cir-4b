"""Prepare a deterministic, image-disjoint tune/holdout manifest for CIRR val."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import CIRQuery

# The November P0/P1 logs used these two positional shards for tuning and evaluation.
PREVIOUS_SHARDS = frozenset({0, 7})
PREVIOUS_SHARD_COUNT = 14


def image_components(queries: list[CIRQuery]) -> list[list[int]]:
    """Collect queries linked directly or transitively by an img_set image."""
    neighbors: list[list[int]] = [[] for _ in queries]
    first_query_by_image: dict[str, int] = {}
    for i, query in enumerate(queries):
        if not query.group_members:
            raise ValueError(f"Missing img_set members for query {query.query_id!r}.")
        for image_id in set(query.group_members) | set(query.reference_ids):
            first = first_query_by_image.setdefault(image_id, i)
            if first != i:
                neighbors[i].append(first)
                neighbors[first].append(i)

    seen: set[int] = set()
    components: list[list[int]] = []
    for i in range(len(queries)):
        if i in seen:
            continue
        pending = [i]
        seen.add(i)
        component: list[int] = []
        while pending:
            current = pending.pop()
            component.append(current)
            for neighbor in neighbors[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=len, reverse=True)


def _sample(indices: list[int], count: int | None, rng: Random) -> list[int]:
    if count is None:
        return sorted(indices)
    if not 1 <= count <= len(indices):
        raise ValueError(f"Requested {count} queries, but the split has {len(indices)} available.")
    return sorted(rng.sample(indices, count))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Official CIRR directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tune-count", type=int)
    parser.add_argument("--holdout-count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    # Use both guard layers because validation annotations may drive model selection.
    ds = CIRRDataset(args.data_dir, split="val", for_training=True)
    query_ids = [q.query_id for q in ds.queries]
    if len(query_ids) != len(set(query_ids)):
        raise SystemExit("CIRR val contains duplicate query IDs.")
    components = image_components(ds.queries)
    if len(components) < 2:
        raise SystemExit("CIRR val needs at least two image components for disjoint evaluation.")
    tune = components[0]
    holdout = [
        i for component in components[1:] for i in component
        if i % PREVIOUS_SHARD_COUNT not in PREVIOUS_SHARDS
    ]
    if not holdout:
        raise SystemExit("No holdout queries remain after excluding the historical shards.")

    rng = Random(args.seed)
    try:
        selected = {
            "tune": _sample(tune, args.tune_count, rng),
            "holdout": _sample(holdout, args.holdout_count, rng),
        }
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, indices in selected.items():
        path = args.output_dir / f"{split}.json"
        path.write_text(json.dumps([query_ids[i] for i in indices], indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(components)} components. Selected {len(selected['tune'])}/{len(tune)} tune and "
        f"{len(selected['holdout'])}/{len(holdout)} holdout queries in {args.output_dir}."
    )


if __name__ == "__main__":
    main()
