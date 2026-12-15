"""Select the CS419 MERIT sample and locate its assets in the official Parquet release."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
from threading import Lock, local
from time import monotonic, sleep

from PIL import Image, ImageOps
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schemas import DatasetSplitGuard

from scripts.import_fashion_cir import write_json


REVISION = "fd1c52c3ce3f1d53f7781afa64f350564cece6e8"
REPOSITORY = "WeiChow/merit"
RESOLVE = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
TREE = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/data"
VIEWER = "https://datasets-server.huggingface.co"
TRAIN = {"chair": 225, "table": 225, "handbag": 75, "backpack": 45, "pants": 30}
HOLDOUT = {"chair": 33, "table": 32, "handbag": 8, "backpack": 7}
GALLERY_SIZE = 2017
CATEGORY = re.compile(r"^Find a product of (.*?) that ", re.IGNORECASE)
_thread = local()
_viewer_lock = Lock()
_viewer_paused_until = 0.0


def session() -> requests.Session:
    if not hasattr(_thread, "session"):
        _thread.session = requests.Session()
    return _thread.session


@dataclass(slots=True, frozen=True)
class Row:
    released_id: int
    category: str
    split: str
    caption: str
    references: tuple[str, ...]
    positives: tuple[str, ...]
    negatives: tuple[str, ...]

    @property
    def image_ids(self) -> set[str]:
        return set((*self.references, *self.positives, *self.negatives))

    def manifest(self) -> dict:
        query_id = f"merit:{self.split}:{self.released_id}"
        return {"source": "MERIT", "original_split": self.split, "category": self.category,
                "released_query_id": self.released_id, "query_id": query_id, "pair_id": query_id,
                "caption": self.caption, "reference_ids": self.references, "positive_ids": self.positives,
                "hard_negative_ids": self.negatives, "other_gallery_relevance": "unjudged"}


def make_bundle(rows: list[Row]) -> dict:
    return {
        "queries": [row.manifest() for row in rows],
        "needed_ids": sorted({image_id for row in rows for image_id in row.image_ids}),
        "gallery_ids": sorted({image_id for row in rows for image_id in (*row.positives, *row.negatives)}),
    }


def read_rows(path: Path, split: str, categories: tuple[str, ...] | None = tuple(TRAIN)) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {category: [] for category in categories or ()}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            caption = item["query instruction"]
            match = CATEGORY.match(caption)
            if not match or (categories is not None and match[1] not in groups) or not item["query"] or not item["pos_candidate"]:
                continue
            row = Row(item["idx"], match[1], split, caption, tuple(map(str, item["query"])),
                      tuple(map(str, item["pos_candidate"])), tuple(map(str, item["hard_negative"])))
            groups.setdefault(row.category, []).append(row)
    return groups


def fit_annotated_gallery(selected: dict[str, list[Row]], eligible: dict[str, list[Row]], targets: set[str]) -> set[str]:
    choices: dict[tuple[str, tuple[str, ...]], list[Row]] = {}
    for category, rows in eligible.items():
        for row in rows:
            if set(row.positives) <= targets:
                choices.setdefault((category, row.positives), []).append(row)

    def negatives(row: Row) -> set[str]:
        return set(row.negatives) - targets

    used = {row.released_id for group in selected.values() for row in group}
    counts = Counter(value for group in selected.values() for row in group for value in negatives(row))
    while len(counts) + len(targets) != GALLERY_SIZE:
        gap = GALLERY_SIZE - len(counts) - len(targets)
        best = None
        for category, rows in selected.items():
            for i, incumbent in enumerate(rows):
                old = negatives(incumbent)
                for candidate in choices[(category, incumbent.positives)]:
                    if candidate.released_id in used:
                        continue
                    new = negatives(candidate)
                    removed = sum(counts[value] == 1 for value in old - new)
                    added = sum(value not in counts for value in new - old)
                    change = added - removed
                    if change * gap <= 0 or abs(change) > abs(gap):
                        continue
                    if best is None or abs(change) > best[0]:
                        best = abs(change), rows, i, incumbent, candidate, old, new
        if best is None:
            raise RuntimeError(f"Cannot fill the MERIT gallery from selected query labels: {len(counts) + len(targets)} IDs")
        _, rows, i, incumbent, candidate, old, new = best
        rows[i] = candidate
        used.remove(incumbent.released_id)
        used.add(candidate.released_id)
        counts.subtract(old)
        counts.update(new)
        counts = +counts
    return set(counts)


def select(root: Path, output: Path) -> dict:
    DatasetSplitGuard.assert_trainable("MERIT", root)
    test = read_rows(root / "queries-test.json", "test")
    holdout = [item for category, quota in HOLDOUT.items() for item in test[category][:quota]]
    if len(holdout) != sum(HOLDOUT.values()):
        raise RuntimeError("Insufficient released MERIT holdout queries")
    holdout_ids = set().union(*(item.image_ids for item in holdout))
    train = read_rows(root / "queries-train.json", "train")
    eligible = {category: [item for item in group if item.image_ids.isdisjoint(holdout_ids)]
                for category, group in train.items()}
    selected = {category: group[:TRAIN[category]] for category, group in eligible.items()}
    if any(len(group) != TRAIN[category] for category, group in selected.items()):
        raise RuntimeError("Insufficient released MERIT train queries after holdout exclusion")

    target_counts = Counter(value for group in selected.values() for row in group for value in row.positives)
    while len(target_counts) > 547:
        replacement = None
        for category, group in selected.items():
            existing = {row.released_id for row in group}
            replacement = next((row for row in eligible[category]
                                if row.released_id not in existing and set(row.positives) <= target_counts.keys()), None)
            if replacement is None:
                continue
            index = next((i for i, row in reversed(list(enumerate(group)))
                          if len(row.positives) == 1 and target_counts[row.positives[0]] == 1
                          and row.positives[0] not in replacement.positives), None)
            if index is not None:
                del target_counts[group[index].positives[0]]
                target_counts.update(replacement.positives)
                group[index] = replacement
                break
        else:
            raise RuntimeError("Cannot obtain the requested 547 MERIT targets")
    if len(target_counts) != 547:
        raise RuntimeError(f"Expected 547 MERIT targets, found {len(target_counts)}")

    targets = set(target_counts)
    negatives = fit_annotated_gallery(selected, eligible, targets)
    train_rows = [row for group in selected.values() for row in group]
    gallery = targets | negatives
    DatasetSplitGuard.assert_no_eval_overlap("MERIT", gallery | {value for row in train_rows for value in row.references})
    plan = {
        "revision": REVISION,
        "train": {"queries": [row.manifest() for row in train_rows], "gallery_ids": sorted(gallery),
                  "gallery_fill_ids": sorted(gallery - targets),
                  "needed_ids": sorted(gallery | set().union(*(row.image_ids for row in train_rows)))},
        "test": {"queries": [row.manifest() for row in holdout],
                 "gallery_ids": sorted({value for row in holdout for value in (*row.positives, *row.negatives)}),
                 "needed_ids": sorted(holdout_ids)},
    }
    write_json(output / "selection_plan.json", plan)
    return plan


class HttpRange(io.RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self) -> int:
        return self.position

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        remaining = self.size - self.position
        length = remaining if size < 0 else min(size, remaining)
        if length <= 0:
            return b""
        bounds = f"{self.position}-{self.position + length - 1}"
        for attempt in range(3):
            try:
                with session().get(self.url, headers={"Range": f"bytes={bounds}"}, stream=True, timeout=(15, 50)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {bounds}/{self.size}":
                        raise OSError(f"Unexpected HTTP Range response for {bounds}")
                    data = response.content
                    if len(data) != length:
                        raise OSError(f"Expected {length} bytes, received {len(data)}")
                self.position += length
                return data
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        raise AssertionError("unreachable")


def shard_rows(item: dict, needed: set[str], cache: Path) -> dict:
    name = Path(item["path"]).stem
    cached = cache / f"{name}.json"
    if cached.is_file():
        return json.loads(cached.read_bytes())
    count = 0
    matches = {}
    with HttpRange(f"{RESOLVE}/{item['path']}", item["size"]) as source:
        file = pq.ParquetFile(source)
        for group_index in range(file.num_row_groups):
            group = file.metadata.row_group(group_index)
            column = next(group.column(i) for i in range(group.num_columns) if group.column(i).path_in_schema == "idx")
            bounds = column.statistics
            if not bounds or not bounds.has_min_max or any(bounds.min <= value <= bounds.max for value in needed):
                ids = file.read_row_group(group_index, columns=["idx"], use_threads=False)["idx"].to_pylist()
                matches.update({value: [count + i, group_index, i] for i, value in enumerate(ids) if value in needed})
            count += group.num_rows
    result = {"shard": item["path"], "size": item["size"], "rows": count, "matches": matches}
    write_json(cached, result)
    return result


def index(output: Path, plan: dict, workers: int, *, splits: tuple[str, ...] = ("test", "train")) -> dict:
    cache_key = sha256(json.dumps([plan[split]["needed_ids"] for split in ("test", "train")]).encode()).hexdigest()[:16]
    cache = output / "shards" / cache_key
    saved = output / "positions.json"
    existing = json.loads(saved.read_bytes()) if saved.is_file() else {}
    response = session().get(TREE, timeout=40)
    response.raise_for_status()
    shards = [item for item in response.json() if item["path"].endswith(".parquet")]
    if len(shards) != 385:
        raise ValueError(f"Expected 385 MERIT shards, found {len(shards)}")
    result = {}
    for split in splits:
        needed = set(plan[split]["needed_ids"])
        previous = existing.get(split, {})
        if previous.get("positions", {}).keys() == needed and not previous.get("missing"):
            result[split] = previous
            print(f"MERIT {split}: reused {len(needed)} verified product positions", flush=True)
            continue
        jobs = sorted((item for item in shards if Path(item["path"]).name.startswith(f"{split}-")),
                      key=lambda item: item["path"])
        indexed = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(shard_rows, item, needed, cache): item["path"] for item in jobs}
            for i, task in enumerate(as_completed(tasks), start=1):
                path = tasks[task]
                try:
                    indexed[path] = task.result()
                except Exception as exc:
                    print(f"{path}: {exc}", flush=True)
                if i % 20 == 0 or i == len(tasks):
                    print(f"MERIT {split}: indexed {i}/{len(tasks)} shards", flush=True)
        if len(indexed) != len(jobs):
            raise RuntimeError(f"MERIT {split} shard indexing incomplete. Cached shards are reusable.")
        offset = 0
        positions = {}
        for path, shard in sorted(indexed.items()):
            for value, (local_offset, group, row) in shard["matches"].items():
                positions.setdefault(value, {"offset": offset + local_offset, "shard": path,
                                             "size": shard["size"], "row_group": group, "row": row})
            offset += shard["rows"]
        result[split] = {"positions": positions, "missing": sorted(needed - positions.keys())}
        write_json(output / "positions.json", result)
        print(f"MERIT {split}: located {len(positions)}/{len(needed)} products", flush=True)
    return result


def pixel_hash(data: bytes) -> tuple[str, str]:
    with Image.open(io.BytesIO(data)) as image:
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
        if extension is None:
            raise ValueError(f"Unexpected image format {image.format}")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return sha256(f"{rgb.size}:".encode() + rgb.tobytes()).hexdigest(), extension


def get(url: str, *, params: dict | None = None) -> requests.Response:
    global _viewer_paused_until
    viewer = url in (f"{VIEWER}/rows", f"{VIEWER}/filter")
    rate_retries = 0
    failures = 0
    while failures < 4:
        if viewer:
            while True:
                with _viewer_lock:
                    delay = _viewer_paused_until - monotonic()
                if delay <= 0:
                    break
                sleep(min(delay, 5))
        try:
            response = session().get(url, params=params, timeout=(12, 75))
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if status == 429 and viewer and rate_retries < 8:
                retry_after = exc.response.headers.get("Retry-After", "")
                reset = re.search(r"\bt=(\d+)", exc.response.headers.get("RateLimit", ""))
                delay = int(retry_after) if retry_after.isdigit() else int(reset[1]) + 1 if reset else 60
                with _viewer_lock:
                    if monotonic() >= _viewer_paused_until:
                        print(f"MERIT viewer rate limited. Resuming queries in {max(delay, 1)} seconds.", flush=True)
                    _viewer_paused_until = max(_viewer_paused_until, monotonic() + max(delay, 1))
                rate_retries += 1
                continue
            failures += 1
            if status < 500 or failures == 4:
                raise
        except requests.RequestException:
            failures += 1
            if failures == 4:
                raise
        sleep(failures)
    raise AssertionError("unreachable")


def viewer_rows(split: str, batch: dict) -> tuple[dict[int, dict], dict[int, str]]:
    params = {"dataset": REPOSITORY, "config": "default", "split": split}
    if any(not image_id.isascii() or not image_id.isdecimal() for image_id in batch):
        raise ValueError("Invalid numeric MERIT product ID")
    where = " OR ".join(f"\"idx\" = '{image_id}'" for image_id in batch)
    try:
        response = get(f"{VIEWER}/filter", params={**params, "where": where, "length": len(batch)})
        found = {item["row_idx"]: item["row"] for item in response.json()["rows"]}
    except (ValueError, KeyError, requests.RequestException):
        found = {}

    offsets = sorted(item["offset"] for item in batch.values() if item["offset"] not in found)
    windows: list[list[int]] = []
    for offset in offsets:
        if not windows or offset - windows[-1][0] >= 100:
            windows.append([])
        windows[-1].append(offset)
    errors = {}
    for window in windows:
        try:
            response = get(f"{VIEWER}/rows", params={**params, "offset": window[0], "length": window[-1] - window[0] + 1})
            found.update({item["row_idx"]: item["row"] for item in response.json()["rows"]})
        except (ValueError, KeyError, requests.RequestException) as exc:
            errors.update(dict.fromkeys(window, str(exc)))
    return found, errors


def fetch_assets(split: str, batch: dict, cache: Path) -> dict[str, str]:
    try:
        found, errors = viewer_rows(split, batch)
    except (ValueError, KeyError, requests.RequestException) as exc:
        return dict.fromkeys(batch, str(exc))
    failed: dict[str, str] = {}
    for image_id, item in batch.items():
        offset = item["offset"]
        if offset in errors:
            failed[image_id] = errors[offset]
            continue
        try:
            row = found[offset]
            if str(row["idx"]) != image_id:
                raise ValueError(f"Viewer row has a different released ID than {image_id}")
            source = row["image"]["src"]
            if not source.startswith(f"{VIEWER}/cached-assets/{REPOSITORY}/--/{REVISION}/"):
                raise ValueError("Unexpected viewer asset source or revision")
            data = get(source).content
            fingerprint, extension = pixel_hash(data)
            path = cache / f"{image_id}{extension}"
            pending = path.with_suffix(".part")
            pending.write_bytes(data)
            pending.replace(path)
            write_json(cache / f"{image_id}.json", {"image_id": image_id, "filename": path.name,
                                                      "pixel_sha256": fingerprint, "category": row["class"],
                                                      "offset": item["offset"], "source_shard": item["shard"]})
        except (KeyError, OSError, ValueError, requests.RequestException) as exc:
            failed[image_id] = str(exc)
    return failed


def cached_asset(cache: Path, image_id: str) -> dict | None:
    try:
        data = json.loads((cache / f"{image_id}.json").read_bytes())
        if (data["image_id"] == image_id and data["filename"] in {f"{image_id}{ext}" for ext in (".jpg", ".png", ".webp")}
                and (cache / data["filename"]).is_file()):
            return data
    except (ValueError, TypeError, KeyError, OSError):
        pass
    return None


def download_assets(split: str, positions: dict, cache: Path, workers: int) -> dict[str, str]:
    cache.mkdir(parents=True, exist_ok=True)
    failures = {}
    pending = {image_id: item for image_id, item in positions.items() if cached_asset(cache, image_id) is None}
    ordered = sorted(pending.items(), key=lambda pair: pair[1]["offset"])
    batches = [dict(ordered[i:i + 40]) for i in range(0, len(ordered), 40)]
    with ThreadPoolExecutor(max_workers=min(workers, 16)) as pool:
        tasks = [pool.submit(fetch_assets, split, batch, cache) for batch in batches]
        for i, task in enumerate(as_completed(tasks), start=1):
            failures.update(task.result())
            if i % 10 == 0 or i == len(tasks):
                print(f"MERIT {split}: completed {i}/{len(tasks)} image batches ({len(failures)} unavailable IDs)", flush=True)
    return failures


def materialize(output: Path, plan: dict, index_data: dict, split: str, workers: int,
                *, holdout_root: Path | None = None, output_split: str | None = None) -> None:
    output_split = output_split or split
    bundle = plan[split]
    cache = output / "image_cache" / split
    positions = index_data[split]["positions"]
    missing_index = index_data[split]["missing"]
    if positions.keys() | set(missing_index) != set(bundle["needed_ids"]):
        raise RuntimeError("The saved MERIT positions do not match the selected image IDs. Re-run shard indexing.")
    failures = {image_id: "ID not found in the released product split" for image_id in missing_index}
    failures.update(download_assets(split, positions, cache, workers))

    assets = {}
    for image_id in positions:
        asset = cached_asset(cache, image_id)
        if asset is None:
            failures.setdefault(image_id, "Missing verified image file")
        else:
            assets[image_id] = asset

    held_pixels = set()
    if split == "train":
        holdout_root = holdout_root or output
        holdout_file = holdout_root / "test_images.json"
        if not holdout_file.is_file():
            raise RuntimeError("The MERIT test holdout must be verified before publishing train.")
        holdout_images = json.loads(holdout_file.read_bytes())
        if holdout_images.keys() != set(plan["test"]["needed_ids"]) or any(
            not (holdout_root / item["path"]).is_file() for item in holdout_images.values()
        ):
            raise RuntimeError("The verified MERIT test holdout does not match the selected image IDs.")
        held_pixels = {item["pixel_sha256"] for item in holdout_images.values()}
    publish(output, output_split, bundle, cache, assets, held_pixels, failures)


def publish(output: Path, output_split: str, bundle: dict, cache: Path, assets: dict,
            held_pixels: set[str], failures: dict[str, str], *, require_multiple: bool = False) -> None:
    """Publish canonical images and query-local labels for the intended use split."""
    cross_split = {image_id for image_id, item in assets.items() if item["pixel_sha256"] in held_pixels}
    available = assets.keys() - cross_split

    queries = []
    excluded = {}
    for query in bundle["queries"]:
        required = {*query["reference_ids"], *query["positive_ids"]}
        if output_split != "train":
            required.update(query["hard_negative_ids"])
        omitted = required - available
        if omitted:
            excluded[query["query_id"]] = sorted(omitted)
            continue
        if require_multiple:
            refs = {assets[i]["pixel_sha256"] for i in query["reference_ids"]}
            pos = {assets[i]["pixel_sha256"] for i in query["positive_ids"]}
            neg = {assets[i]["pixel_sha256"] for i in query["hard_negative_ids"] if i in available}
            if len(pos) < 2 or len(neg - pos - refs) < 2:
                excluded[query["query_id"]] = "Fewer than two distinct positives or usable hard negatives"
                continue
        queries.append(dict(query))

    references = {value for query in queries for value in query["reference_ids"]}
    positives = {value for query in queries for value in query["positive_ids"]}
    labels = set()
    for query in queries:
        refs = {assets[i]["pixel_sha256"] for i in query["reference_ids"]}
        labels.update(i for i in query["hard_negative_ids"] if i in available and
                      (not require_multiple or assets[i]["pixel_sha256"] not in refs))
    gallery = positives | labels
    # Give published positives first choice of a canonical ID. Keep every released ID as an alias.
    canonical = {}
    aliases = {}
    for image_id in sorted(gallery | references | positives | labels, key=lambda value: (value not in positives, value not in gallery, value)):
        digest = assets[image_id]["pixel_sha256"]
        aliases[image_id] = canonical.setdefault(digest, image_id)

    gallery_index = {aliases[value] for value in gallery}
    reference_index = {aliases[value] for value in references}
    images = {}
    for image_id, canonical_id in aliases.items():
        item = dict(assets[image_id])
        item["canonical_id"] = canonical_id
        item["path"] = f"images/{output_split}/{assets[canonical_id]['filename']}"
        images[image_id] = item
    for query in queries:
        query["gallery_positive_ids"] = sorted({aliases[value] for value in query["positive_ids"]})
        invalid = set(query["gallery_positive_ids"])
        if require_multiple:
            invalid.update(aliases[i] for i in query["reference_ids"])
        query["gallery_hard_negative_ids"] = sorted({aliases[value] for value in query["hard_negative_ids"]
                                                     if value in aliases and aliases[value] in gallery_index} - invalid)
        query["reference_paths"] = [images[value]["path"] for value in query["reference_ids"]]

    if output_split == "train":
        DatasetSplitGuard.assert_no_eval_overlap("MERIT", images)
    stats = {"planned_queries": len(bundle["queries"]), "queries": len(queries),
             "queries_by_category": dict(Counter(item["category"] for item in queries)),
             "planned_gallery_ids": len(bundle["gallery_ids"]), "gallery_ids_with_images": len(gallery),
             "gallery_unique_images": len(gallery_index), "reference_ids": len(references),
             "reference_only_ids": len(references - gallery), "reference_unique_images": len(reference_index),
             "reference_only_unique_images": len(reference_index - gallery_index), "positive_ids": len(positives),
             "distinct_images": len(canonical), "duplicate_ids": len(aliases) - len(canonical),
             "cross_split_duplicate_ids": sorted(cross_split), "unavailable_ids": failures, "excluded_queries": excluded}
    write_json(output / f"{output_split}_summary.json", stats)
    if output_split != "train" and excluded:
        raise RuntimeError(f"Incomplete MERIT holdout: {len(excluded)} queries lack a released image; see test_summary.json")
    for canonical_id in canonical.values():
        source = cache / assets[canonical_id]["filename"]
        target = output / images[canonical_id]["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            target.hardlink_to(source)
        elif require_multiple and not target.samefile(source):
            if pixel_hash(target.read_bytes())[0] != assets[canonical_id]["pixel_sha256"]:
                raise ValueError(f"Existing MERIT image differs from the verified cache: {target}")
    write_json(output / f"{output_split}_queries.json", queries)
    write_json(output / f"{output_split}_gallery.json", sorted(gallery_index))
    write_json(output / f"{output_split}_images.json", images)
    print(f"MERIT {output_split}: {len(queries)} queries, {len(gallery_index)} distinct gallery images, "
          f"{len(references)} reference IDs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/external_cir/sources/merit"))
    parser.add_argument("--output", type=Path, default=Path("data/external_cir/merit"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--images-only", choices=("test", "train", "all"))
    args = parser.parse_args()
    plan = select(args.sources, args.output)
    for split in ("test", "train"):
        print(f"MERIT {split}: {len(plan[split]['queries'])} queries, {len(plan[split]['gallery_ids'])} gallery IDs, "
              f"{len(plan[split]['needed_ids'])} total image IDs", flush=True)
    if args.images_only:
        saved = json.loads((args.output / "positions.json").read_bytes())
        for split in (("test", "train") if args.images_only == "all" else (args.images_only,)):
            materialize(args.output, plan, saved, split, args.workers)
    elif not args.plan_only:
        locations = index(args.output, plan, args.workers)
        for split in ("test", "train"):
            materialize(args.output, plan, locations, split, args.workers)
