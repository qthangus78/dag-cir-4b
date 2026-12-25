"""V10 training plan: complete Qwen 8B top-20 lists plus light label supervision."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile

import yaml

from lora_data import CONFIGS, Guard, Row, check_row, read, sha
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import CIRQuery

TRAIN = "cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train"
VAL = "cir_split_1212_val"
ARCHIVE = "teacher-v8-s1-rerank8b-11641.bin"
SUPPLEMENT = "data/external_cir/fashioniq_train_500_addition"
OA = "OACIRR Fashion"


def settings() -> Row:
    return yaml.safe_load((CONFIGS / "reranker_lora_v10.yaml").read_bytes())


def fingerprint(data: Path, folders: list[Path]) -> str:
    """Digest every gallery and reference image of both snapshots, keyed by path."""
    names = set()
    for folder, split in zip(folders, ("train", "val"), strict=True):
        names.update(c["image_path"] for c in read(folder/f"corpus_{split}.json"))
        names.update(p for r in read(folder/f"queries_{split}.json") for p in r.get("reference_paths", []))
    if len(names) != 38319 or any(not p.startswith("../") or ".." in Path(p[3:]).parts for p in names):
        raise ValueError("Unexpected gallery paths")
    paths = sorted(p[3:] for p in names)
    result = sha256()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, digest in zip(paths, pool.map(sha, (data/p for p in paths)), strict=True):
            result.update(f"{path} {digest}\n".encode())
    return result.hexdigest()


def weighted_row(row: Row, ignored: set[str], cfg: Row, *, allow_reviewed: bool = False) -> Row:
    """Split the positive weight between original and added labels, and drop ignored images."""
    source = row["source"]
    gt = row["original_positive_ids"] if source == OA else row["target_hard"]
    teacher = set(row.get("qwen32b_positive", [])) - set(gt)
    provisional = set(row.get("provisional_positive_ids", [])) - set(gt)
    reviewed = set(row.get("confirmed_extra_positive_ids", []))
    if (not gt or set(row["positive_ids"]) != set(gt) | teacher | provisional | reviewed
            or (provisional and source != "LaSCo") or (reviewed and source != OA and not allow_reviewed)
            or sum(map(bool, (teacher, provisional, reviewed))) > 1):
        raise ValueError(row["query_id"])
    ignored = ignored - set(gt)
    pos = [i for i in row["positive_ids"] if i not in ignored]
    neg = [i for i in row["hard_negative_ids"] if i not in ignored and i not in gt]
    m = len(pos) - len(gt)
    mass = cfg["rho"] * m / (m + cfg["kappa"])
    if provisional and m:
        mass = cfg["provisional_mass"]
    weights = [(1-mass)/len(gt) if i in gt else mass/m for i in pos]
    if not math.isclose(sum(weights), 1.) or len(set(pos+neg)) != len(pos+neg):
        raise ValueError("Invalid supervision")
    if neg:
        weights.extend([cfg["negative_weight"][source]] * len(neg))
    return dict(query_id=row["query_id"], source=source, target_hard=gt, positive_ids=pos,
                hard_negative_ids=neg, weights=weights)


def teacher_logit(score: float) -> float:
    probability = min(1 - 1e-6, max(1e-6, score))
    return math.log(probability / (1 - probability))


def teacher_list(raw: Row, row: Row, aliases: dict[str, str]) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Return the list used by KL, without repeated pictures, and the logit of all 20 scored images."""
    items = sorted(raw["candidates"], key=lambda item: item["rerank_rank"])
    ids = [item["image_id"] for item in items]
    if (raw["query_id"] != row["query_id"] or raw["source"] != row["source"] or raw["split"] != "train"
            or raw["reference_ids"] != row["reference_ids"]
            or raw["modification_text"] != row["modification_text"]
            or raw.get("train_eligible") is not False or raw.get("valid_for_submission") is not False
            or raw.get("fallback_mode", False) is not False
            or len(set(ids)) != 20 or set(ids) & set(row["reference_ids"])
            or [item["rerank_rank"] for item in items] != list(range(1, 21))
            or any(not 0 <= item["rerank_score"] <= 1 for item in items)):
        raise ValueError(f"Invalid teacher list {raw['query_id']}")
    # math.log differs in the last bit between Windows and Linux. Rounding keeps one schedule digest.
    logits = {item["image_id"]: round(teacher_logit(item["rerank_score"]), 9) + 0.0 for item in items}
    # The archive stores the picture path. The FashionIQ supplement has no repeated pictures.
    seen = {aliases.get(path, path) for path in raw.get("reference_paths", [])}
    kept = []
    for item in items:
        path = item.get("image_path", item["image_id"])
        key = aliases.get(path, path)
        if key not in seen:
            seen.add(key)
            kept.append((item["image_id"], logits[item["image_id"]]))
    return kept, logits


def supervise(label: Row, group: list[tuple[str, float]], logits: dict[str, float], cfg: Row) -> Row:
    """Attach the list and drop labelled negatives that the teacher ranks above every scored positive."""
    positives = list(zip(label["positive_ids"], label["weights"][:len(label["positive_ids"])], strict=True))
    ceiling = max((logits[i] for i, _ in positives if i in logits), default=0.0)
    negatives = [i for i in label["hard_negative_ids"] if logits.get(i, ceiling) <= ceiling]
    weight = cfg["negative_weight"][label["source"]] / max(1, len(negatives))
    return dict(query_id=label["query_id"], source=label["source"], listwise=group, positives=positives,
                negatives=[(i, weight) for i in negatives],
                dropped=len(label["hard_negative_ids"]) - len(negatives))


def images(row: Row) -> list[str]:
    """All pictures scored for one query, with the teacher list first."""
    return list(dict.fromkeys(i for name in ("listwise", "positives", "negatives") for i, _ in row[name]))


def split(rows: dict[str, Row], cfg: Row) -> tuple[list[Row], list[Row]]:
    """Hold out a fixed KL probe, then draw one shuffled epoch."""
    rng = random.Random(cfg["seed"])
    by_source: dict[str, list[str]] = {}
    for i in sorted(rows):
        by_source.setdefault(rows[i]["source"], []).append(i)
    probe, epoch = [], []
    for source, ids in sorted(by_source.items()):
        if source == "CIRR":
            ids = [i for i in ids if {j for j, _ in rows[i]["listwise"]} & set(rows[i]["targets"])]
        rng.shuffle(ids)
        held = cfg["probe"].get(source, 0)
        end = held + cfg["cirr_queries"] if source == "CIRR" else len(ids)
        if len(ids) < end or end <= held:
            raise ValueError(f"Not enough {source} teacher lists")
        probe += ids[:held]
        epoch += ids[held:end]
    rng.shuffle(epoch)
    return [rows[i] for i in epoch], [rows[i] for i in probe]


def digest(epoch: list[Row], probe: list[Row]) -> str:
    payload = json.dumps([epoch, probe], ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def teacher_rows(archive: Path, supplement: Path) -> Iterator[Row]:
    with ZipFile(archive) as bundle:
        info = json.loads(bundle.read("manifest.json"))
        if info["train_eligible"] is not False or info["valid_for_submission"] is not False:
            raise ValueError("Unexpected teacher status")
        with bundle.open("reranked_top20.jsonl") as stream:
            yield from map(json.loads, stream)
    with (supplement / "teacher_top20.jsonl").open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def load(data: Path, archive: Path, supplement: Path, meta: Row, cfg: Row
         ) -> tuple[dict[str, CIRQuery], dict[str, str], list[Row], list[Row]]:
    """Verify every pinned input, then rebuild the epoch and the held-out probe."""
    train = data / TRAIN
    for path in (train, archive, supplement):
        Guard.assert_trainable("LoRA V10", path)
    for source in cfg["expected"]:
        Guard.assert_trainable(source, train)
    for folder, name in ((train, "train"), (supplement, "supplement")):
        for file, expected in meta["manifests"][name].items():
            if sha(folder / file) != expected:
                raise ValueError(f"Changed training file {name}/{file}")
    if sha(archive) != meta["teacher"]:
        raise ValueError("Changed teacher archive")
    if any(read(folder / "summary.json")["train_eligible"] is not True for folder in (train, supplement)):
        raise ValueError("Snapshot is not marked for training")

    queries: dict[str, CIRQuery] = {}
    paths: dict[str, str] = {}
    raw_rows: dict[str, Row] = {}
    labels: dict[str, Row] = {}
    for folder in (train, supplement):
        dataset = CIRRDataset(folder, split="train", for_training=True)
        gallery = {item.image_id: item.image_path for item in dataset.corpus}
        Guard.assert_no_eval_overlap("LoRA V10", [*gallery, *(i for q in dataset.queries for i in q.reference_ids)])
        if gallery.keys() & paths.keys():
            raise ValueError("Repeated gallery ID")
        paths.update(gallery)
        for query, row in zip(dataset.queries, read(folder / "queries_train.json"), strict=True):
            i, source = query.query_id, row["source"]
            if (i != row["query_id"] or i in queries or len(query.reference_ids) != (2 if source == "MERIT" else 1)
                    or (source != OA and row["train_eligible"] is not True)):
                raise ValueError(f"Unexpected training row {i}")
            label = weighted_row(row, set(meta["ignore"].get(i, [])), cfg, allow_reviewed=folder == supplement)
            truth = dataset.qrels[i]
            check_row(label, query, source, gallery, truth.positive_ids, truth.hard_negative_ids)
            queries[i], raw_rows[i], labels[i] = query, row, label
    if Counter(row["source"] for row in raw_rows.values()) != cfg["expected"]:
        raise ValueError("Unexpected source counts")
    if any(row["query_id"] in raw_rows for row in read(data / VAL / "queries_val.json")):
        raise ValueError("Validation query found in the training snapshot")

    rows: dict[str, Row] = {}
    for raw in teacher_rows(archive, supplement):
        i = raw["query_id"]
        if i in rows:
            raise ValueError(f"Repeated teacher query {i}")
        group, logits = teacher_list(raw, raw_rows[i], meta["aliases"])
        if not logits.keys() <= paths.keys():
            raise ValueError(f"Unknown teacher image in {i}")
        rows[i] = dict(supervise(labels[i], group, logits, cfg), targets=labels[i]["target_hard"])
    if len(rows) != cfg["teacher_queries"]:
        raise ValueError("Incomplete teacher")
    epoch, probe = split(rows, cfg)
    if meta.get("schedule") not in (None, digest(epoch, probe)):
        raise ValueError("Schedule differs from the local preflight")
    missing = [p for row in epoch + probe for p in (*queries[row["query_id"]].reference_paths,
               *(paths[i] for i in images(row))) if not Path(p).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} images, first {missing[0]}")
    return queries, paths, epoch, probe


def summarize(epoch: list[Row], probe: list[Row]) -> Row:
    by_source: dict[str, Counter[str]] = {}
    for row in epoch:
        by_source.setdefault(row["source"], Counter()).update(
            queries=1, list_images=len(row["listwise"]), images=len(images(row)), positives=len(row["positives"]),
            negatives=len(row["negatives"]), dropped_negatives=row["dropped"])
    return dict(queries=len(epoch), images=sum(c["images"] for c in by_source.values()), by_source=by_source,
                probe=Counter(row["source"] for row in probe), probe_images=sum(len(r["listwise"]) for r in probe))
