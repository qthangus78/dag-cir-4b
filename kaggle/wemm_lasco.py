"""Pick LaSCo train queries and hard photos with WeMM-Embedding-2B, before the S1 and 8B teachers score them.

stage: CPU notebook with Internet. Saves COCO train2014 unchanged and a fixed pool of LaSCo train queries.
run:   GPU notebook without Internet. WeMM ranks all COCO photos for every pooled query, drops the queries that the sentence
       alone solves and collects a gallery of hard photos. It also finds unscored photos for the MERIT queries with few 8B scores.
Train data only, PinPoint is not opened. No COCO photo of the validation set is offered. The MERIT gallery is the one of the earlier
train pack: it shares unlabelled photos with the validation gallery, but no reference and no correct photo of a validation query.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any
from zipfile import ZipFile

import numpy as np

from lora_data import Guard, Row, read, save, sha

POOL, PHOTOS, SUMMARY = "lasco_pool.json", "train2014.zip", "lasco_inputs.json"
PREFIX = "coco2017:"             # COCO keeps a photo's number in every release, so one name shows overlap between sets
Table = Sequence[Sequence[int]] | np.ndarray


def photo_id(number: int) -> str:
    return f"{PREFIX}{number:012d}"


def pick_pool(rows: list[Row], banned: set[str], min_words: int, size: int) -> list[Row]:
    """A fixed random pool. Each reference photo, target photo and sentence is used once."""
    pool, used = [], {"reference": set(), "target": set(), "text": set(), "id": set()}
    for row in sorted(rows, key=lambda r: (sha256(str(r["qid"]).encode()).hexdigest(), r["query-text"])):
        text = " ".join(row["query-text"].split())
        reference, target = photo_id(row["query-image"][0]), photo_id(row["target-image"][0])
        key = {"reference": reference, "target": target, "text": text.lower().rstrip(" ."), "id": row["qid"]}
        if (len(text.split()) < min_words or text.endswith("?") or reference == target or {reference, target} & banned
                or any(value in used[name] for name, value in key.items())):
            continue
        for name, value in key.items():
            used[name].add(value)
        pool.append({"query_id": f"lasco:train:{row['qid']}", "source": "LaSCo", "original_split": "train", "reference_ids": [reference],
                     "modification_text": text, "positive_ids": [target]})
        if len(pool) == size:
            return pool
    raise ValueError(f"Only {len(pool)} usable LaSCo queries")


def collect(required: Iterable[int], ranked: Table, size: int) -> tuple[list[int], int]:
    """Required photos first, then rank 1 of every query, rank 2 and so on. Also returns the last rank that was reached."""
    chosen = dict.fromkeys(required)
    if len(chosen) > size:
        raise ValueError(f"{len(chosen)} required photos do not fit in {size}")
    for rank, column in enumerate(np.asarray(ranked).T, 1):
        for photo in column.tolist():
            if len(chosen) == size:
                return list(chosen), rank
            if photo >= 0:
                chosen[photo] = None
    return list(chosen), len(np.asarray(ranked).T)


def missing_photos(query: Row, nearest: list[str], scored: int) -> list[str]:
    """The closest photos that the 8B teacher has not scored yet, enough to reach `scored` in total."""
    done = {*query["teacher_ids"], *query["reference_ids"], *query["positive_ids"], *query.get("target_copy_ids", ())}
    return [i for i in nearest if i not in done][:max(0, scored - len(query["teacher_ids"]))]


def stage(cfg: Row, banned: list[int], out: Path) -> None:
    from wemm_data import download

    lasco = cfg["lasco"]
    Guard.assert_trainable("LaSCo queries", out)
    out.mkdir(parents=True, exist_ok=True)
    source = download(lasco["queries_url"], out / "lasco_train.json")
    if sha(source) != lasco["queries_sha256"]:
        raise ValueError("Unexpected LaSCo release")
    pool = pick_pool(read(source), {photo_id(n) for n in banned}, lasco["min_words"], lasco["pool"])
    Guard.assert_no_eval_overlap("LaSCo queries", {i for q in pool for i in q["reference_ids"] + q["positive_ids"]})
    source.unlink()
    save(out / POOL, pool)
    release = download(lasco["photos_url"], out / PHOTOS, lasco["photos_bytes"])
    with ZipFile(release) as archive:
        numbers = {int(Path(n).stem.rsplit("_", 1)[1]) for n in archive.namelist() if n.endswith(".jpg")}
        if broken := archive.testzip():
            raise ValueError(f"Damaged photo {broken}")
    lost = {i for q in pool for i in q["reference_ids"] + q["positive_ids"]} - {photo_id(n) for n in numbers}
    if len(numbers) != lasco["photos"] or lost:
        raise ValueError(f"{len(numbers)} photos, {len(lost)} photos of the pool are missing")
    save(out / SUMMARY, {"queries": len(pool), "photos": len(numbers), "photos_bytes": release.stat().st_size, "pool_sha256": sha(out / POOL),
                         "banned": sorted(banned), "train_only": True, "valid_for_submission": False})
    print("Staged", len(pool), "queries and", len(numbers), "photos", flush=True)


def coco_photos(staged: Path, scratch: Path) -> dict[str, str]:
    """Every photo of the release that is not in the validation set."""
    summary = read(staged / SUMMARY)
    if sha(staged / POOL) != summary["pool_sha256"]:
        raise ValueError("Unexpected query pool")
    folder = scratch / "coco"
    if (staged / PHOTOS).is_file():
        if (staged / PHOTOS).stat().st_size != summary["photos_bytes"]:
            raise ValueError("Incomplete COCO archive")
        with ZipFile(staged / PHOTOS) as archive:
            archive.extractall(folder)
    else:   # Kaggle may show an archive as a folder
        folder = staged
    files = {photo_id(int(p.stem.rsplit("_", 1)[1])): str(p) for p in folder.rglob("COCO_train2014_*.jpg")}
    if len(files) != summary["photos"]:
        raise ValueError(f"Found {len(files)} COCO photos")
    banned = {photo_id(n) for n in summary["banned"]}
    return {i: files[i] for i in sorted(files.keys() - banned)}


def run(folders: dict[str, Path], pack_sha: str, model_folder: Path, embedder: Row, cfg: Row, scratch: Path, out: Path, started: float,
        provenance: Row) -> Row:
    from embed_lora import encode_all, load_pack
    from embed_teacher_round2 import rank_gallery
    from src.models.backbones import l2_normalize
    from wemm_data import check_release
    from wemm_trial import WeMMBackbone, check_card

    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    Guard.assert_trainable("LaSCo queries", folders["lasco"])
    rows, _, merit_gallery, merit_paths = load_pack(folders["pack"], folders, scratch, pack_sha)
    merit = [q for q in rows if q["source"] == "MERIT" and len(q["teacher_ids"]) < cfg["merit"]["scored"]]
    coco = coco_photos(folders["lasco"], scratch)
    pool = read(folders["lasco"] / POOL)
    Guard.assert_no_eval_overlap("LaSCo queries", coco)
    report: Row = {**provenance, "purpose": "train data selection", "teacher_only": True, "valid_for_submission": False,
                   **{key: embedder[key] for key in ("name", "revision", "sha256")}, "wording": cfg["wording"],
                   "coco_photos": len(coco), "pool": len(pool), "merit_queries": len(merit), "merit_gallery": len(merit_gallery)}
    print(json.dumps(report, indent=1), f"\nInputs ready after {time.monotonic() - started:.0f}s", flush=True)

    check_release(model_folder, embedder)
    backbone = WeMMBackbone(model_folder, embedder)
    backbone.instruction = embedder["query_instructions"][cfg["wording"]]
    report["card_cosines"] = check_card(backbone, embedder["card"])

    def unit(name: str, encoder: Any, values: list[Any]) -> np.ndarray:
        return l2_normalize(encode_all(name, encoder, values, cfg["batch"]))

    def rank(name: str, queries: list[Row], paths: dict[str, str], gallery: list[str]) -> tuple[dict[str, Row], np.ndarray]:
        joint = unit(f"{name} queries", backbone.encode_queries, [([paths[i] for i in q["reference_ids"]], q["modification_text"]) for q in queries])
        text = unit(f"{name} sentences", backbone.encode_queries, [([], q["modification_text"]) for q in queries])
        photos = unit(f"{name} photos", backbone.encode_images, [paths[i] for i in gallery])
        for part, value in (("queries", joint), ("sentences", text), ("photos", photos)):
            np.save(out / f"{name}_{part}.npy", value.astype(np.float16))   # kept, so a later problem costs no second encoding
        return rank_gallery(joint, text, photos, gallery, queries, embedder["device"])

    # 1. MERIT: photos that the 8B teacher should still score.
    ranks, nearest = rank("merit", merit, merit_paths, merit_gallery)
    extra = [{"query_id": q["query_id"], "scored": len(q["teacher_ids"]), "target_rank": ranks[q["query_id"]]["target_rank"],
              "text_rank": ranks[q["query_id"]]["text_rank"],
              "new_ids": missing_photos(q, [merit_gallery[n] for n in near if n >= 0], cfg["merit"]["scored"])}
             for q, near in zip(merit, nearest.tolist(), strict=True)]
    save(out / "merit_extra.json", extra)
    report |= {"merit_new_pairs": sum(len(r["new_ids"]) for r in extra), "merit_short": sum(r["scored"] + len(r["new_ids"]) < cfg["merit"]["scored"] for r in extra)}
    save(out / "run.json", report)

    # 2. LaSCo: queries that need the photo, and the photos that WeMM confuses with their targets.
    ids = list(coco)
    ranks, nearest = rank("lasco", pool, coco, ids)
    hard = [n for n, q in enumerate(pool) if ranks[q["query_id"]]["text_rank"] > cfg["solved_by_text"]]
    chosen = hard[:cfg["lasco"]["queries"]]
    save(out / "lasco_ranks.json", [{k: ranks[q["query_id"]][k] for k in ("query_id", "target_rank", "text_rank")} for q in pool])
    place = {i: n for n, i in enumerate(ids)}
    required = [place[i] for n in chosen for i in (*pool[n]["reference_ids"], *pool[n]["positive_ids"])]
    gallery, last = collect(required, nearest[chosen], cfg["lasco"]["gallery"])
    np.save(out / "lasco_top100.npy", nearest[chosen])
    save(out / "lasco_photo_ids.json", ids)                           # row numbers of the two arrays above
    save(out / "lasco_gallery.json", sorted(ids[n] for n in gallery))
    save(out / "lasco_queries.json", [{**pool[n], **{k: ranks[pool[n]["query_id"]][k] for k in ("target_rank", "text_rank")}} for n in chosen])
    report |= {"solved_by_text": len(pool) - len(hard), "queries": len(chosen), "required_photos": len(set(required)), "gallery": len(gallery),
               "last_rank_used": last, "complete": len(chosen) == cfg["lasco"]["queries"] and len(gallery) == cfg["lasco"]["gallery"],
               "minutes": round((time.monotonic() - started) / 60, 1)}
    save(out / "run.json", report)
    print(json.dumps(report, indent=1), flush=True)
    return report
