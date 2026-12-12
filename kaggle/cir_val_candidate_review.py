"""Load the locked CIRR val shortlist for offline supplemental-label review."""

from __future__ import annotations

from pathlib import Path

from cir_candidate_runtime import FLAGS, pair_record
from cir_labels_core import file_hash, read_json


PURPOSE = "cirr_val_candidate_review"
METADATA = ("captions/cap.rc2.val.json", "image_splits/split.rc2.val.json")


def load_val_inputs(config: dict, root: Path) -> tuple[list[dict], dict[str, Path]]:
    if (config.get("split") != "val" or config.get("purpose") != PURPOSE
            or any(config.get(key) is not value for key, value in FLAGS.items())):
        raise ValueError("Expected an offline CIRR val review configuration")
    if config["source_hashes"] != {name: file_hash(root / name) for name in METADATA}:
        raise ValueError("Mounted CIRR val metadata differs from the frozen roster")

    paths = read_json(root / METADATA[1])
    annotations = {f'cirr:val:{row["pairid"]}': row for row in read_json(root / METADATA[0])}
    cohort = config["cohort"]
    count = config["cohort_size"]
    if (len(cohort) != count or len({case["base_query_id"] for case in cohort}) != count
            or len({case["img_set_id"] for case in cohort}) != count):
        raise ValueError("CIRR val roster must use distinct queries and img_sets")

    pairs, selected = [], set()
    for case in cohort:
        qid = case["base_query_id"]
        annotation = annotations[qid]
        reference, anchor = annotation["reference"], annotation["target_hard"]
        if (reference, anchor, annotation["caption"], annotation["img_set"]["id"]) != (
            case["reference_id"], case["anchor_id"], case["modification"], case["img_set_id"]
        ):
            raise ValueError(f"CIRR val annotation differs for {qid}")
        items = case["candidates"]
        ids = {row["image_id"] for row in items}
        slots = {row["selection_slot"] for row in items}
        if (not 1 <= len(items) <= 8 or len(ids) != len(items) or len(slots) != len(items)
                or reference in ids or not slots <= set(range(1, 9))):
            raise ValueError(f"Invalid shortlist for {qid}")
        aliases = set()
        for item in items:
            image_id = item["image_id"]
            equivalent = set(item["equivalent_candidate_ids"])
            if (image_id not in equivalent or equivalent & aliases or reference in equivalent
                    or (anchor in equivalent) != (image_id == anchor) or not equivalent <= paths.keys()):
                raise ValueError(f"Invalid pixel-group membership for {qid} and {image_id}")
            aliases.update(equivalent)
            pairs.append({
                **pair_record(case, image_id, item, "shortlist"),
                "equivalent_candidate_ids": item["equivalent_candidate_ids"],
                "existing_target_soft": item["existing_target_soft"],
            })
        selected.update(ids | {reference, anchor})

    roots = [root / "dev"]
    if root.name == "cirr":
        roots.append(root.parent / "dev")
    directories = [directory.resolve() for directory in roots]
    assets = {}
    for image_id in sorted(selected):
        relative = Path(paths[image_id])
        if relative.is_absolute() or relative.drive or ".." in relative.parts or relative.parts[:1] != ("dev",):
            raise ValueError(f"Invalid path for val image {image_id}")
        for directory in directories:
            candidate = directory.joinpath(*relative.parts[1:]).resolve()
            if not candidate.is_relative_to(directory):
                raise ValueError(f"Val image resolves outside the gallery: {image_id}")
            if candidate.is_file():
                assets[image_id] = candidate
                break
        else:
            raise FileNotFoundError(f"CIRR val image {image_id} is missing")
    return pairs, assets
