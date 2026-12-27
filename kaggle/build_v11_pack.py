"""Build the two private data packs of LoRA V11 from local files. Uploads nothing.

    python kaggle/build_v11_pack.py

train/v11_train.bin: queries, 8B lists, labels and where each photo lies on Kaggle. No validation query or photo.
eval/v11_eval.bin:   the 1,403 validation queries, and the WeMM lists and V10 scores of the 1,000 PinPoint queries
                     without any PinPoint label. Only the evaluation process opens it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_s1_top50 import PACK as PHOTO_PACK, TEACHER
from build_shared_qwen_benchmark import OWNER
from lora_data import Guard, Row, read, save, sha
from lora_v10_plan import SUPPLEMENT, TRAIN
from lora_v11_plan import check, digest, join_scores, make_row, pick, settings

DATA, WORK = ROOT / "data/cir", ROOT / "outputs/reranker_lora_v11"
TOP50 = ROOT / "artifacts/s1_top50"
LASCO = ROOT / "artifacts/kaggle/cs419-lasco-s1-rerank-8b/lasco_teacher"
V10_RUN = ROOT / "artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10"
V10_OVERLAY = ROOT / "artifacts/kaggle/cir-reranker-lora/v10/overlay.json"
PINPOINT_RUN = ROOT / "outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint"
TRAIN_SLUG, EVAL_SLUG = "cs419-reranker-v11-train", "cs419-reranker-v11-eval"
# Released val or test queries of these sources are not added from the older lists. The top-50 lists keep the MERIT test
# queries that the team already trains on, see docs/report/README.md.
OFFICIAL_EVAL = {"FashionIQ", "M-FashionIQ", "MERIT"}


def lines(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def coco(image_id: str, release: str) -> list[str]:
    number = image_id.split(":")[1]
    return ["lasco", f"COCO_train2014_{number}.jpg"] if release == "train2014" else ["coco", f"{number}.jpg"]


def teacher_lists() -> tuple[dict[str, Row], set[str]]:
    """Every S1 order with its 8B scores: the new top 50 first, then older top-20 lists that it does not cover."""
    found: dict[str, Row] = {}
    for path in (TOP50, LASCO, TEACHER, ROOT / SUPPLEMENT):
        Guard.assert_trainable("LoRA V11 teacher", path)
    for folder in (TOP50, LASCO):
        run = read(folder / "run.json")
        if run["fallback_mode"] or any(sha(folder / n) != run["files_sha256"][n] for n in ("s1_top50.jsonl", "teacher_scores.jsonl")):
            raise ValueError(f"Changed teacher run {folder}")
        orders = {r["query_id"]: r for r in lines(folder / "s1_top50.jsonl")}
        for row in lines(folder / "teacher_scores.jsonl"):
            query = orders[row["query_id"]]
            found[row["query_id"]] = dict(query=query | {"source": row["source"]}, order=query["s1_ids"],
                                          scores=dict(zip(row["candidate_ids"], row["scores"], strict=True)), label=query)
    full = set(found)

    def older() -> Iterable[Row]:
        with ZipFile(TEACHER) as archive, archive.open("reranked_top20.jsonl") as stream:
            yield from map(json.loads, stream)
        yield from lines(ROOT / SUPPLEMENT / "teacher_top20.jsonl")

    for row in older():
        if row["query_id"] not in found and row["source"] != "CIRR":
            items = sorted(row["candidates"], key=lambda c: c["s1_rank"])
            found[row["query_id"]] = dict(query=row, order=[c["image_id"] for c in items],
                                          scores={c["image_id"]: c["rerank_score"] for c in items}, label=None)
    return found, full


def photo_places(train: list[Row]) -> dict[str, list[str]]:
    """Where the notebook finds each photo: the mounted dataset or a member of an uploaded archive."""
    with ZipFile(PHOTO_PACK) as archive:
        places = json.loads(archive.read("manifest.json"))["files"]
    base = ROOT / "data" / TRAIN
    places |= {r["image_id"]: ["base", r["image_path"].removeprefix("../")] for r in read(base / "corpus_train.json")}
    for query in read(base / "queries_train.json"):
        for i, path in zip(query["reference_ids"], query.get("reference_paths", []), strict=False):
            places.setdefault(i, ["base", path.removeprefix("../")])
    for path in (ROOT / SUPPLEMENT / "corpus_train.json", ROOT / SUPPLEMENT / "queries_train.json"):
        for row in read(path):
            pairs = [(row["image_id"], row["image_path"])] if "image_id" in row else zip(row["reference_ids"], row.get("reference_paths", []))
            for i, p in pairs:
                places.setdefault(i, ["supplement", f"{SUPPLEMENT}/{p}" if not p.startswith("../") else p.removeprefix("../")])
    return places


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


def train_pack(cfg: Row) -> tuple[Row, Row]:
    for path in (DATA / "train", DATA / "train_embed", ROOT / "data" / TRAIN, PHOTO_PACK, V10_OVERLAY, V10_RUN / "draw_order.json"):
        Guard.assert_trainable("LoRA V11", path)
    train, embed = (read(DATA / name / "queries_train.json") for name in ("train", "train_embed"))
    val = read(DATA / "val/queries_val.json")
    held_queries = {q["query_id"] for q in val}
    held_photos = {i for q in val for i in (*q["reference_ids"], *q["positive_ids"])}
    old_labels, new_labels = ({q["query_id"]: q for q in rows} for rows in (train, embed))
    ignore = read(V10_OVERLAY)["ignore"]
    found, full = teacher_lists()
    order = read(V10_RUN / "draw_order.json")
    seen = {*order["epoch"], *order["probe"]}

    local: dict[str, Path] = {}
    for name, split in (("train", "train"), ("train_embed", "train"), ("val", "val")):
        for c in read(DATA / name / f"corpus_{split}.json"):
            local.setdefault(c["image_id"], DATA / name / c["image_path"])
        for q in {"train": train, "train_embed": embed, "val": val}[name]:
            for i, p in zip(q["reference_ids"], q.get("reference_paths", []), strict=False):
                local.setdefault(i, DATA / name / p)
    wanted = {i for f in found.values() for i in (*f["order"], *f["scores"], *f["query"]["reference_ids"])} | held_photos
    wanted |= {i for q in (*train, *embed) if q["query_id"] in found for i in (*q["positive_ids"], *q["hard_negative_ids"])}
    WORK.mkdir(parents=True, exist_ok=True)
    same = identical(wanted, local, WORK / "photo_sha.json")
    held_content = {same[i] for i in held_photos if i in same}
    banned = held_photos | {i for i in wanted if same.get(i, i) in held_content}

    rows, skipped = {}, Counter()
    for i, item in found.items():
        query, label = item["query"], new_labels.get(i) or old_labels.get(i) or item["label"]
        source = query["source"]
        if i in held_queries:
            skipped[source, "validation query"] += 1
            continue
        if i not in full and source in OFFICIAL_EVAL and label["original_split"] != "train":
            skipped[source, "released val or test query"] += 1
            continue
        if {*query["reference_ids"], *label["positive_ids"]} & banned:
            skipped[source, "shares a photo with a validation query"] += 1
            continue
        if label["reference_ids"] != query["reference_ids"] or label["modification_text"] != query["modification_text"]:
            raise ValueError(f"Labels and teacher disagree on {i}")
        label = dict(label, source=source)
        if i not in new_labels:   # the embedder labels already left these out
            drop = set(ignore.get(i, []))
            label["positive_ids"] = [p for p in label["positive_ids"] if p not in drop]
            label["hard_negative_ids"] = [n for n in label.get("hard_negative_ids", []) if n not in drop]
        history = dict(zip(label.get("teacher_ids", []), label.get("teacher_scores", []), strict=True))
        scores = join_scores(history, item["scores"], i)
        try:
            rows[i] = make_row(query, label, item["order"], scores, banned, same, cfg)
        except ValueError as error:
            skipped[source, str(error).split(":")[0]] += 1
    epoch, probe = pick(rows, seen, full, cfg)
    print("Skipped", {f"{a}: {b}": n for (a, b), n in sorted(skipped.items())})
    print("Drawn", Counter(r["source"] for r in epoch))
    plan = check(epoch, probe, banned, cfg)
    plan["new_to_v10"] = sum(r["query_id"] not in seen for r in epoch)

    used = {i for r in epoch + probe for i in (*r["reference_ids"], *(j for name in ("listwise", "positives", "negatives") for j, _ in r[name]))}
    places = photo_places(train)
    files = {i: places[i] if i in places else coco(i, "train2014") for i in sorted(used) if i in places or i.startswith("coco2017:")}
    if lost := used - files.keys():
        raise ValueError(f"{len(lost)} photos have no place on Kaggle: {sorted(lost)[:3]}")
    Guard.assert_no_eval_overlap("LoRA V11", used)
    Guard.assert_no_eval_overlap("LoRA V11", {i.split(":", 1)[-1] for i in used})
    return dict(config=cfg, schedule=digest(epoch, probe), epoch=epoch, probe=probe, files=files,
                photo_pack_sha256=sha(PHOTO_PACK)), plan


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


def write_pack(folder: Path, name: str, slug: str, title: str, payload: Row, note: str) -> Row:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("manifest.json"), raw, compress_type=ZIP_DEFLATED)
    save(folder / "dataset-metadata.json", dict(id=f"{OWNER}/{slug}", title=title, licenses=[{"name": "other"}], description=note))
    return dict(path=str(path.relative_to(ROOT)), sha256=sha(path), megabytes=round(path.stat().st_size / 1e6, 1))


def main() -> None:
    cfg = settings()
    train, plan = train_pack(cfg)
    report = dict(plan=plan, schedule=train["schedule"],
                  train=write_pack(WORK / "train", "v11_train.bin", TRAIN_SLUG, "CS419 Reranker V11 Train", train,
                                   "Private academic train queries, photo IDs and 8B scores. Original terms apply."),
                  eval=write_pack(WORK / "eval", "v11_eval.bin", EVAL_SLUG, "CS419 Reranker V11 Eval", eval_pack(),
                                  "Private evaluation only. Never used for training."))
    save(WORK / "packs.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
