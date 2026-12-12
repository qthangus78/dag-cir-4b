"""Browse the locked CIRR train shortlist and its saved judge proposals."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import ExifTags, Image, ImageOps

from app.explorer import _view
from kaggle.cir_candidate_judge import original_label
from kaggle.cir_labels_core import digest, file_hash, read_json, write_rows

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "artifacts" / "kaggle"
MINING = KAGGLE / "cirr-s1-mining-qwen8b" / "download" / "cirr-s1-mining-review.zip"
JUDGE = KAGGLE / "cirr-candidate-judge"
SAVED = JUDGE / "sources-top8-direct" / "verified-output"
REJUDGE_SOURCES = (
    ("checklist_retry", "Checklist retry", KAGGLE / "cirr-hard-anchor-v1" / "historical-output"),
    ("direct_first", "Direct-first", KAGGLE / "cirr-anchor-rejudge-kim-pending"),
)
ASSETS = ROOT / "app" / "cirr_review_assets"
LABELS = {"positive", "negative", "hard_negative"}
NEGATIVE_LABELS = {"negative", "hard_negative"}
LABEL_PRIORITY = {None: 0, "negative": 1, "hard_negative": 2, "uncertain": 3, "positive": 4}
router = APIRouter()


def _zip_rows(archive: ZipFile, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(name).splitlines() if line.strip()]


def _judgment(
    label: str | None,
    first: dict[str, Any],
    direct: dict[str, Any] | None,
    batch: str,
) -> dict[str, Any] | None:
    if label not in LABEL_PRIORITY or label is None:
        return None
    if direct:
        evidence = [direct["observation"]] if direct.get("observation") else []
    elif label in LABELS:
        checks = (first.get("result") or {}).get("checks", [])
        status = "pass" if label == "positive" else "fail"
        evidence = [
            check["evidence"] for check in checks
            if check.get("status") == status and check.get("evidence")
        ]
    else:
        evidence = []
    return {
        "label": label,
        "batch": batch,
        "method": "Direct" if direct else "Source-ID",
        "probability_fallback": bool(direct and direct.get("probability_fallback")),
        "evidence": evidence,
    }


def _load_judgments(
    archive_hash: str, pairs: dict[str, tuple[str, str, str]],
) -> dict[str, dict[str, Any]]:
    judgments = {}
    complete_batches = set()
    for file in sorted(SAVED.rglob("cirr-candidate-judge-top8.zip")):
        with ZipFile(file) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            config = json.loads(archive.read("run_config.json"))
            if config["mining_sha256"] != archive_hash or manifest["status"] != "complete":
                continue
            for name in ("run_config.json", "proposals.jsonl"):
                if sha256(archive.read(name)).hexdigest() != manifest["artifact_hashes"][name]:
                    raise ValueError(f"Checksum mismatch in {file.name}: {name}")
            batch = file.relative_to(SAVED).parts[0]
            complete_batches.add(batch)
            for row in _zip_rows(archive, "proposals.jsonl"):
                pair_id = row["pair_id"]
                if pairs.get(pair_id) != (row["query_id"], row["candidate_id"], row["modification"]):
                    raise ValueError(f"Judge pair differs from shortlist: {pair_id}")
                decision = _judgment(row["visual_label"], row["first_pass"], row["direct"], batch)
                if decision:
                    judgments[pair_id] = decision

    for file in sorted(SAVED.rglob("run_config.json")):
        batch = file.relative_to(SAVED).parts[0]
        if batch in complete_batches or not (file.parent / "first_pass").is_dir():
            continue
        config = read_json(file)
        if config["mining_sha256"] != archive_hash:
            continue
        for case in config["cohort"]:
            for candidate in case["candidates"]:
                query_id, image_id = case["base_query_id"], candidate["image_id"]
                pair_id = digest([query_id, image_id])[:24]
                if pairs.get(pair_id) != (query_id, image_id, case["modification"]):
                    raise ValueError(f"Checkpoint pair differs from shortlist: {pair_id}")
                first_path = file.parent / "first_pass" / f"{pair_id}.json"
                if pair_id in judgments or not first_path.is_file():
                    continue
                first = read_json(first_path)
                if first["pair_id"] != pair_id or first["request"]["modification"] != case["modification"]:
                    raise ValueError(f"Invalid first-pass checkpoint: {pair_id}")
                label = original_label(first["result"], case["modification"])
                direct = None
                if label not in LABELS:
                    direct_path = file.parent / "direct" / f"{pair_id}.json"
                    if direct_path.is_file():
                        direct = read_json(direct_path)
                        if direct["pair_id"] != pair_id:
                            raise ValueError(f"Invalid direct checkpoint: {pair_id}")
                        label = direct["visual_label"] if not direct.get("error") else None
                    else:
                        label = None
                decision = _judgment(label, first, direct, batch)
                if decision:
                    judgments[pair_id] = decision
    return judgments


def _probe_labels(pairs: dict[str, tuple[str, str, str]]) -> dict[str, str]:
    directory = JUDGE / "score-probe-30541" / "verified-output"
    data = directory / "rows.jsonl"
    if not data.is_file() or not (directory / "manifest.json").is_file():
        return {}
    if file_hash(data) != read_json(directory / "manifest.json")["artifact_hashes"][data.name]:
        raise ValueError("Score probe checksum mismatch")
    return {
        row["pair_id"]: row["direct"]["visual_label"]
        for row in map(json.loads, data.read_bytes().splitlines())
        if row["variant"] == "images_only"
        and (row["query_id"], row["candidate_id"], row["modification"]) == pairs.get(row["pair_id"])
        and row["direct"]["visual_label"] in LABELS
    }


def _load_rejudgments(
    archive_hash: str, pairs: dict[str, tuple[str, str, str]], anchor_pairs: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    history = defaultdict(list)
    for stage, method, directory in REJUDGE_SOURCES:
        seen_queries = set()
        for path in sorted(directory.rglob("cirr-anchor-rejudge.zip")):
            with ZipFile(path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                config = json.loads(archive.read("run_config.json"))
                if config["mining_sha256"] != archive_hash or manifest["status"] != "complete":
                    continue
                for name in ("run_config.json", "queries.jsonl", "proposals.jsonl"):
                    if sha256(archive.read(name)).hexdigest() != manifest["artifact_hashes"][name]:
                        raise ValueError(f"Checksum mismatch in {path}: {name}")
                queries = _zip_rows(archive, "queries.jsonl")
                rows = _zip_rows(archive, "proposals.jsonl")

            anchors = {query["query_id"]: query for query in queries}
            counts = Counter(row["query_id"] for row in rows)
            if (
                len(anchors) != len(queries) or len(queries) != manifest["query_count"]
                or len(rows) != manifest["pair_count"] or set(counts) != anchors.keys()
                or any(count != 8 for count in counts.values())
                or seen_queries.intersection(anchors)
                or manifest["train_eligible"] is not False or manifest["valid_for_submission"] is not False
            ):
                raise ValueError(f"Invalid rejudge cohort in {path}")
            seen_queries.update(anchors)

            seen_pairs = set()
            for row in rows:
                query_id, pair_id = row["query_id"], row["pair_id"]
                query = anchors[query_id]
                is_target = pair_id == anchor_pairs.get(query_id)
                visual, proposed = row["visual_label"], row["proposed_label"]
                if (
                    pair_id in seen_pairs
                    or pairs.get(pair_id) != (query_id, row["candidate_id"], row["modification"])
                    or query["anchor_pair_id"] != anchor_pairs.get(query_id)
                    or row["is_official_anchor"] != is_target
                    or visual not in LABEL_PRIORITY or visual is None
                    or proposed not in LABEL_PRIORITY or proposed is None
                    or (is_target and (visual != query["anchor_final_label"] or proposed != "positive"))
                ):
                    raise ValueError(f"Invalid rejudge pair in {path}: {pair_id}")
                seen_pairs.add(pair_id)
                observations = (row["observation"] or {}).get("observations") or []
                evidence = [observations] if isinstance(observations, str) else [
                    item["evidence"] for item in observations if item.get("evidence")
                ]
                history[pair_id].append({
                    "stage": stage, "method": method, "batch": path.relative_to(directory).parts[0],
                    "run_id": manifest["run_id"], "label": visual, "proposed_label": proposed,
                    "manual_review": row["manual_review"], "probability_fallback": False, "evidence": evidence,
                })
    return history


def _image(image_id: str) -> dict[str, str]:
    return {"id": image_id, "url": f"/api/explorer/cirr-train/image/{quote(image_id, safe='')}"}


def _pixel_key(path: str | Path) -> tuple[tuple[int, int], bytes]:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return rgb.size, sha256(rgb.tobytes()).digest()


def _candidate_pixel_keys(
    shortlist: dict[str, list[dict[str, Any]]], paths: dict[str, str],
) -> dict[str, tuple[tuple[int, int], bytes]]:
    dimensions = {}
    for image_id, path in paths.items():
        with Image.open(path) as image:
            size = image.size
            orientation = image.getexif().get(ExifTags.Base.Orientation)
            dimensions[image_id] = size[::-1] if orientation in (5, 6, 7, 8) else size

    # Only candidates of the same displayed dimensions can match in a query.
    comparable_ids = set()
    for candidates in shortlist.values():
        ids = [candidate["id"] for candidate in candidates]
        counts = Counter(dimensions[image_id] for image_id in ids)
        comparable_ids.update(image_id for image_id in ids if counts[dimensions[image_id]] > 1)

    return {
        image_id: _pixel_key(path) if image_id in comparable_ids else (dimensions[image_id], b"")
        for image_id, path in paths.items()
    }


def _deduplicate_candidates(
    ranked: list[dict[str, Any]], pixel_keys: dict[str, tuple[tuple[int, int], bytes]],
) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for candidate in ranked:
        groups[pixel_keys[candidate["id"]]].append(candidate)

    kept = []
    for group in groups.values():
        representative = next((candidate for candidate in group if candidate["is_target"]), group[0])
        label = max((candidate["source_proposed_label"] for candidate in group), key=LABEL_PRIORITY.__getitem__)
        duplicates = [
            {"id": candidate["id"], "pair_id": candidate["pair_id"],
             "source_proposed_label": candidate["source_proposed_label"],
             "judgment_history": candidate.get("judgment_history", [])}
            for candidate in group if candidate is not representative
        ]
        kept.append({**representative, "proposed_label": label, "duplicates": duplicates})
    return sorted(kept, key=lambda candidate: candidate["rerank_rank"])


@lru_cache(maxsize=1)
def _cohort() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    with ZipFile(MINING) as archive:
        queries = _zip_rows(archive, "queries.jsonl")
        candidates = _zip_rows(archive, "candidates.jsonl")
        manifest = json.loads(archive.read("manifest.json"))

    query_index = {query["base_query_id"]: query for query in queries}
    shortlist = defaultdict(list)
    pairs = {}
    anchor_pairs = {}
    for candidate in candidates:
        query_id, image_id = candidate["base_query_id"], candidate["image_id"]
        query = query_index[query_id]
        pair_id = digest([query_id, image_id])[:24]
        if (
            pair_id in pairs or candidate["split"] != "train"
            or not query_id.startswith("cirr:train:") or query["split"] != "train"
            or image_id in query["reference_ids"]
            or candidate["modification_text"] != query["modification_text"]
            or candidate["is_official_anchor"] != (image_id == query["anchor_positive"])
        ):
            raise ValueError(f"Invalid locked candidate: {pair_id}")
        pairs[pair_id] = (query_id, image_id, query["modification_text"])
        if candidate["is_official_anchor"]:
            anchor_pairs[query_id] = pair_id
        shortlist[query_id].append({
            **_image(image_id), "pair_id": pair_id,
            "slot": candidate["selection_slot"],
            "rerank_rank": candidate["rerank_rank"], "rerank_score": candidate["rerank_score"],
            "s1_rank": candidate["s1_rank"], "s1_score": candidate["s1_score"],
            "selection_branch": candidate["selection_branch"],
            "is_target": candidate["is_official_anchor"],
        })

    if (len(query_index) != len(queries) or len(queries) != manifest["query_count"]
            or len(candidates) != manifest["selected_count"]):
        raise ValueError("Shortlist size differs from manifest")

    archive_hash = file_hash(MINING)
    judgments = _load_judgments(archive_hash, pairs)
    rejudgments = _load_rejudgments(archive_hash, pairs, anchor_pairs)
    probe = _probe_labels(pairs)
    images = _view("cirr-train").images
    pixel_keys = _candidate_pixel_keys(shortlist, {
        image_id: images[image_id].image_path
        for image_id in dict.fromkeys(candidate["image_id"] for candidate in candidates)
    })
    summaries = []
    details = {}
    for query_id, query in query_index.items():
        ranked = sorted(shortlist[query_id], key=lambda candidate: candidate["rerank_rank"])
        if sorted(candidate["slot"] for candidate in ranked) != list(range(1, 9)) or ranked[0]["rerank_rank"] != 1:
            raise ValueError(f"Expected a 6+2 shortlist with the reranker top 1: {query_id}")
        for candidate in ranked:
            pair_id = candidate["pair_id"]
            first = judgments.get(pair_id)
            first_proposal = "positive" if candidate["is_target"] else first and first["label"]
            history = []
            if first:
                history.append({**first, "stage": "top8", "proposed_label": first_proposal})
            history.extend(rejudgments.get(pair_id, ()))
            candidate["judge"] = history[-1] if history else None
            candidate["judgment_history"] = history
            candidate["source_proposed_label"] = history[-1]["proposed_label"] if history else first_proposal
            candidate["probe_label"] = probe.get(pair_id)
        target = next((candidate for candidate in ranked if candidate["is_target"]), None)
        target_judge = target and target["judge"]
        top1_judge = ranked[0]["judge"]
        deduplicated = _deduplicate_candidates(ranked, pixel_keys)
        aliases = {
            duplicate["pair_id"]: {"pair_id": candidate["pair_id"], "candidate_id": candidate["id"]}
            for candidate in deduplicated for duplicate in candidate["duplicates"]
        }
        summary = {
            "id": query_id,
            "text": query["modification_text"],
            "target_id": query["anchor_positive"],
            "target_in_shortlist": target is not None,
            "anchor_conflict": bool(target_judge and target_judge["label"] in NEGATIVE_LABELS),
            "judged_count": sum(candidate["judge"] is not None for candidate in ranked),
            "original_candidate_count": len(ranked),
            "review_aliases": aliases,
            "top1_label": top1_judge and top1_judge["label"],
            "additional_positive_count": sum(
                candidate["proposed_label"] == "positive" and not candidate["is_target"]
                for candidate in deduplicated
            ),
        }
        summaries.append(summary)
        details[query_id] = {
            **summary,
            "references": [_image(image_id) for image_id in query["reference_ids"]],
            "target": _image(query["anchor_positive"]),
            "candidates": deduplicated,
        }
    return summaries, details, archive_hash


def _open_cohort() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    try:
        return _cohort()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Thiếu ZIP shortlist CIRR hoặc tệp chấm cục bộ.") from exc
    except (OSError, BadZipFile, KeyError, ValueError) as exc:
        raise HTTPException(422, "Artifact rà CIRR chưa qua kiểm tra dữ liệu. Xem log máy chủ.") from exc


@router.get("/cirr-review", include_in_schema=False)
def review_page() -> FileResponse:
    return FileResponse(ASSETS / "index.html")


@router.get("/api/cirr-review/queries")
def review_queries() -> dict[str, Any]:
    summaries, _, archive_hash = _open_cohort()
    return {"cohort": archive_hash, "queries": summaries}


@router.get("/api/cirr-review/queries/{query_id}")
def review_query(query_id: str) -> dict[str, Any]:
    _, queries, _ = _open_cohort()
    if query_id not in queries:
        raise HTTPException(404, "Query không thuộc shortlist CIRR đã khóa.")
    return queries[query_id]


def _write_deduplicated_proposals(destination: Path) -> None:
    _, queries, archive_hash = _cohort()
    write_rows(destination, (
        {
            "query_id": query["id"],
            "reference_ids": [image["id"] for image in query["references"]],
            "modification": query["text"],
            "official_target_id": query["target_id"],
            "candidate_id": candidate["id"],
            "pair_id": candidate["pair_id"],
            "source_proposed_label": candidate["source_proposed_label"],
            "proposed_label": candidate["proposed_label"],
            "visual_label": candidate["judge"] and candidate["judge"]["label"],
            "judgment_history": candidate["judgment_history"],
            "is_official_anchor": candidate["is_target"],
            "selection_slot": candidate["slot"],
            "rerank_rank": candidate["rerank_rank"],
            "duplicates": candidate["duplicates"],
            "cohort_sha256": archive_hash,
            "train_eligible": False,
            "valid_for_submission": False,
        }
        for query in queries.values() for candidate in query["candidates"]
    ))


if __name__ == "__main__":
    _write_deduplicated_proposals(ROOT / "artifacts" / "cirr_review_dedup" / "proposals.jsonl")
