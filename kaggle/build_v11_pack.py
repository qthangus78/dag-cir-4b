"""Build the two private data packs of LoRA V11-B from data/cir/train. Uploads nothing.

    python kaggle/build_v11_pack.py --output outputs/reranker_lora_v11b
    python kaggle/build_v11_pack.py --version v11c --output outputs/reranker_lora_v11c

All labels and 8B scores come from src/data/cir_train.py. Previously uploaded training photo
locations are kept separately from the retired V11 training labels, see ADR 0028.

train/v11_train.bin: queries, 8B lists, labels and where each photo lies on Kaggle. No validation query or photo.
                     It also carries the photos that the finished V11 pack did not name. Both Kaggle accounts hold the others.
eval/v11_eval.bin:   the 1,403 validation queries, and the WeMM lists and V10 scores of the 1,000 PinPoint queries
                     without any PinPoint label. Only the evaluation process opens it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_s1_top50 import PACK as PHOTO_PACK
from build_shared_qwen_benchmark import OWNER
from lora_data import Guard, Row, read, save, sha
from lora_v10_plan import TRAIN
from lora_v11_plan import check, digest, make_row, pick, settings
from src.data.cir_train import load_corpus, load_queries, load_teacher, undisputed

DATA, WORK = ROOT / "data/cir", ROOT / "outputs/reranker_lora_v11b"
PHOTO_LOCATIONS = ROOT / "outputs/reranker_lora_v11c/photo_locations.json"
UPLOADED = ROOT / "outputs/reranker_lora_v11/train/v11_train.bin"
COCO = DATA / "photos/lasco_train2014"
V10_RUN = ROOT / "artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10"
PINPOINT_RUN = ROOT / "outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint"
TRAIN_SLUG, EVAL_SLUG = "cs419-reranker-v11b-train", "cs419-reranker-v11-eval"
# Released val or test queries of these sources are not added from the older lists. The top-50 lists keep the MERIT test
# queries that the team already trains on, see docs/report/README.md.
OFFICIAL_EVAL = {"CIRR", "FashionIQ", "M-FashionIQ", "MERIT"}
MAX_CARRIED = 1500   # photos inside the pack. More than this means that the wrong photo list was read


def lines(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def coco(image_id: str, release: str) -> list[str]:
    number = image_id.split(":")[1]
    return ["lasco", f"COCO_train2014_{number}.jpg"] if release == "train2014" else ["coco", f"{number}.jpg"]


def identical(ids: set[str], local: dict[str, Path], cache: Path) -> dict[str, str]:
    """Map every photo to one ID per file content. LaSCo photos are not stored here and have one ID each."""
    def state(i: str) -> list[int]:
        info = local[i].stat()
        return [info.st_size, info.st_mtime_ns]

    held = sorted(i for i in ids if i in local)
    known: dict[str, list[Any]] = read(cache) if cache.is_file() else {}
    with ThreadPoolExecutor(16) as pool:
        states = dict(zip(held, pool.map(state, held), strict=True))
        # A cached hash counts only while the file keeps its size and time.
        todo = [i for i in held if i not in known or known[i][1:] != states[i]]
        known |= {i: [digest_, *states[i]] for i, digest_ in zip(todo, pool.map(lambda i: sha(local[i]), todo), strict=True)}
    if todo:
        save(cache, known)
    first: dict[str, str] = {}
    return {i: first.setdefault(known[i][0], i) for i in held}


def train_pack(cfg: Row) -> tuple[Row, Row, dict[str, Path]]:
    for path in (ROOT / "data" / TRAIN, PHOTO_PACK, V10_RUN / "draw_order.json"):
        Guard.assert_trainable("LoRA V11", path)
    labels, found = {q["query_id"]: undisputed(q) for q in load_queries()}, load_teacher()
    val = read(DATA / "val/queries_val.json")
    held_queries = {q["query_id"] for q in val}
    held_photos = {i for q in val for i in (*q["reference_ids"], *q["positive_ids"])}
    full = {i for i, item in found.items() if item["top50"]}
    order = read(V10_RUN / "draw_order.json")
    seen = {*order["epoch"], *order["probe"]}

    local: dict[str, Path] = {}
    local |= load_corpus()
    for c in read(DATA / "val/corpus_val.json"):
        local.setdefault(c["image_id"], DATA / "val" / c["image_path"])
    for name, queries in (("train", labels.values()), ("val", val)):
        for q in queries:
            for i, p in zip(q["reference_ids"], q.get("reference_paths") or [], strict=False):
                local.setdefault(i, DATA / name / p)
    wanted = {i for f in found.values() for i in (*f["s1_ids"], *f["scores"], *f["reference_ids"])} | held_photos
    wanted |= {i for q in labels.values() if q["query_id"] in found for i in (*q["positive_ids"], *q["hard_negative_ids"])}
    local |= {i: path for i in wanted - local.keys() if i.startswith("coco2017:") and (path := COCO / f"{i.split(':')[1]}.jpg").is_file()}
    WORK.mkdir(parents=True, exist_ok=True)
    same = identical(wanted, local, WORK / "photo_sha.json")
    held_content = {same[i] for i in held_photos if i in same}
    banned = held_photos | {i for i in wanted if same.get(i, i) in held_content}

    rows, skipped = {}, Counter()
    for i, item in found.items():
        label, source = labels[i], item["source"]
        if not item["s1_ids"]:
            skipped[source, "no S1 list"] += 1
            continue
        if i in held_queries or {*item["reference_ids"], *label["positive_ids"]} & banned:
            raise ValueError(f"Validation photo or query in the train set: {i}")
        if i not in full and source in OFFICIAL_EVAL and label["original_split"] != "train":
            skipped[source, "released val or test query"] += 1
            continue
        if (label["source"], label["reference_ids"], label["modification_text"]) != (source, item["reference_ids"], item["modification_text"]):
            raise ValueError(f"Labels and teacher disagree on {i}")
        try:
            rows[i] = make_row(item, label, item["s1_ids"], item["scores"], banned, same, cfg)
        except ValueError as error:
            skipped[source, str(error).split(":")[0]] += 1
    judged = {i for i in rows if labels[i].get("qwen32b_positive") or labels[i].get("qwen32b_negative_ids")} if cfg["queries"].get("judged_first") else set()
    if missing := {i for i, q in labels.items() if q.get("qwen32b_positive") and i not in found}:
        raise ValueError(f"{len(missing)} queries judged by the 32B have no 8B list")
    epoch, probe = pick(rows, seen, full, cfg, judged)
    print("Skipped", {f"{a}: {b}": n for (a, b), n in sorted(skipped.items())})
    print("Drawn", Counter(r["source"] for r in epoch))
    plan = check(epoch, probe, banned, cfg)
    plan["cirr_judged_by_32b"] = sum(r["source"] == "CIRR" and r["query_id"] in judged for r in epoch)
    plan["cirr_several_correct"] = sum(r["source"] == "CIRR" and len(r["positives"]) > 1 for r in epoch)
    plan["new_to_v10"] = sum(r["query_id"] not in seen for r in epoch)

    used = {i for r in epoch + probe for i in (*r["reference_ids"], *(j for name in ("listwise", "positives", "negatives") for j, _ in r[name]))}
    locations = PHOTO_LOCATIONS if PHOTO_LOCATIONS.is_file() else UPLOADED
    Guard.assert_trainable("Training photo locations", locations)
    if locations == PHOTO_LOCATIONS:
        places = read(locations)
    else:
        with ZipFile(locations) as archive:
            places = json.loads(archive.read("manifest.json"))["files"]
    files = {i: places[i] for i in sorted(used & places.keys())}
    carried = {f"photos/{n}{local[i].suffix}": i for n, i in enumerate(sorted(used - files.keys()))}
    if len(carried) > MAX_CARRIED:
        raise ValueError(f"{len(carried)} photos are not on Kaggle yet: {list(carried.values())[:3]}")
    files |= {i: ["pack", member] for member, i in carried.items()}
    Guard.assert_no_eval_overlap("LoRA V11", used)
    Guard.assert_no_eval_overlap("LoRA V11", {i.split(":", 1)[-1] for i in used})
    return dict(config=cfg, schedule=digest(epoch, probe), epoch=epoch, probe=probe, files=files,
                photo_pack_sha256=sha(PHOTO_PACK)), plan, {member: local[i] for member, i in carried.items()}


def eval_pack() -> Row:
    """Validation rows with labels, and PinPoint rows without labels."""
    queries, corpus = (read(DATA / f"val/{name}_val.json") for name in ("queries", "corpus"))
    old = ROOT / "data/cir_split_1212_val"
    base = {c["image_id"]: c["image_path"].removeprefix("../") for c in read(old / "corpus_val.json")}
    for q in read(old / "queries_val.json"):
        for i, p in zip(q["reference_ids"], q.get("reference_paths") or [], strict=False):
            base.setdefault(i, p.removeprefix("../"))
    held_out = set(read(DATA / "val/source_summary.json")["lasco_100"]["query_ids"])
    lasco = {i for q in queries if q["query_id"] in held_out for i in (*q["reference_ids"], *q["positive_ids"])}
    earlier = read(ROOT / "data/CIRR/image_splits/split.rc2.val.json") | read(ROOT / "data/CIRR/image_splits/split.rc2.train.json")

    def place(i: str) -> list[str]:
        if i in base:
            return ["base", base[i]]
        if i in earlier:
            return ["base", "CIRR/" + earlier[i].removeprefix("./")]
        if i.startswith("coco2017:"):
            return coco(i, "train2014" if i in lasco else "unlabeled2017")
        raise ValueError(f"No place for {i}")

    ids = [c["image_id"] for c in corpus]
    files = {i: place(i) for i in dict.fromkeys((*ids, *(i for q in queries for i in q["reference_ids"])))}
    keep = ("query_id", "source", "modification_text", "reference_ids", "positive_ids", "hard_negative_ids")
    run = read(PINPOINT_RUN / "run.json")
    if not run["complete"] or run["labels_scored"] or run["queries"] != 1000 or run["depth"] != 100:
        raise ValueError("Unexpected PinPoint run")
    drop = ("reference_paths", "candidate_paths")
    pinpoint = [{k: v for k, v in r.items() if k not in drop} for r in lines(PINPOINT_RUN / "wemm_stage1.jsonl")]
    return dict(val=dict(queries=[{k: q.get(k, []) for k in keep} for q in queries], gallery=ids, files=files,
                         sha256=read(DATA / "summary.json")["sets"]["val"]["sha256"]),
                sample=dict(records=pinpoint, source_sha256=sha(PINPOINT_RUN / "wemm_stage1.jsonl")))


def write_pack(folder: Path, name: str, slug: str, title: str, payload: Row, note: str,
               photos: dict[str, Path] | None = None) -> Row:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("manifest.json"), raw, compress_type=ZIP_DEFLATED)
        for member, photo in (photos or {}).items():
            archive.writestr(ZipInfo(member), photo.read_bytes())
    save(folder / "dataset-metadata.json", dict(id=f"{OWNER}/{slug}", title=title, licenses=[{"name": "other"}], description=note))
    return dict(path=str(path.relative_to(ROOT)), sha256=sha(path), megabytes=round(path.stat().st_size / 1e6, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New folder for the packs.")
    parser.add_argument("--version", choices=("v11b", "v11c"), default="v11b")
    options = parser.parse_args()
    output = options.output.resolve()
    if (output / "packs.json").exists():
        raise FileExistsError(f"{output} already holds packs that a finished run refers to. Choose a new folder.")
    cfg = settings(options.version)
    train, plan, photos = train_pack(cfg)
    plan["carried_photos"] = len(photos)
    report = dict(plan=plan, schedule=train["schedule"],
                  train=write_pack(output / "train", "v11_train.bin", TRAIN_SLUG, "CS419 Reranker V11-B Train", train,
                                   "Private academic train queries, photo IDs and 8B scores. Original terms apply.", photos),
                  eval=write_pack(output / "eval", "v11_eval.bin", EVAL_SLUG, "CS419 Reranker V11 Eval", eval_pack(),
                                  "Private evaluation only. Never used for training."))
    save(output / "packs.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
