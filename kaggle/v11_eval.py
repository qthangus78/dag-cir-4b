"""Validation and report steps of LoRA V11. Each one runs in its own process, never inside the training process.

precheck:  before training, every photo of the later steps must be in the mounted archives
shortlist: WeMM reads the 1,403 validation queries and 62,434 photos and keeps 100 photos per query
validate:  V11 scores these lists, then its checkpoint and settings are written to lock.json
pinpoint:  only after lock.json exists, V11 scores the fixed 1,000 PinPoint queries. No PinPoint label is read here (DR-02)

V10 is not scored in this run. Its comparison needs the saved lists and the rule of ADR 0028, not the PinPoint report.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import numpy as np

from lora_data import CONFIGS, Row, read, save, sha
from lora_v11_plan import settings
from lora_v11_train import ADAPTER, unpack_photos

RECORDS, LOCK = "val_wemm_top100.jsonl", "lock.json"
EMBEDDER = "wemm_v10.yaml"
WEMM_PARAMETERS = 1_940_577_088   # WeMM with the cut vocabulary and no output head, ADR 0027


def open_pack(pack: Path, expected: str) -> Row:
    if sha(pack) != expected:
        raise ValueError("Changed V11 evaluation pack")
    with ZipFile(pack) as archive:
        return json.loads(archive.read("manifest.json"))


def register_release(release: Path) -> None:
    """Fill the evaluation registry before training starts. No label and no query text is read."""
    import pyarrow.parquet as pq

    from src.data.pinpoint_dataset import _signature
    from src.data.schemas import DatasetSplitGuard

    columns = ["query_image_signature", "query_image_signature2"]
    references = pq.read_table(release / "pinpoint_licensed.parquet", columns=columns).to_pydict()
    ids = set((release / "index_signatures.txt").read_text(encoding="utf-8").splitlines())
    ids.update(sig for key in columns for item in references[key] if (sig := _signature(item)))
    DatasetSplitGuard.register_eval_only(release, ids)
    if len(DatasetSplitGuard._load_registry(DatasetSplitGuard.registry_path())) < DatasetSplitGuard.MIN_REGISTRY_SIZE:
        raise RuntimeError("Incomplete evaluation registry before training")


def precheck(folders: dict[str, Path], pack: Path, expected: str, out: Path) -> None:
    """A photo that is missing only from a later step would otherwise show up after hours of training."""
    from collections import defaultdict

    data = open_pack(pack, expected)
    wanted: dict[str, set[str]] = defaultdict(set)
    for root, member in data["val"]["files"].values():
        wanted[root].add(member)
    lost = {"base": [m for m in sorted(wanted.pop("base")) if not (folders["base"] / m).is_file()]}
    for root, members in wanted.items():
        source = folders[root]
        if source.is_dir():
            names = {p.name for p in source.rglob("*.jpg")}
        else:
            with ZipFile(source) as archive:
                names = {Path(n).name for n in archive.namelist()}
        lost[root] = sorted({Path(m).name for m in members} - names)
    shards: dict[str, set[str]] = defaultdict(set)
    for record in data["sample"]["records"]:
        for i in (*record["reference_ids"], *record["candidate_ids"]):
            shards[i[0]].add(f"{i}.jpg")   # the exact member that the report step extracts
    lost["mirror"] = []
    for shard, members in sorted(shards.items()):
        with ZipFile(folders["mirror"] / "images" / f"images_{shard}.zip") as archive:
            lost["mirror"] += sorted(members - set(archive.namelist()))
    if "wemm" in folders and not (folders["wemm"] / "model/model.safetensors").is_file():   # V12 needs no embedder
        lost["wemm"] = ["model.safetensors"]
    save(out / "precheck.json", {k: dict(missing=len(v), first=v[:3]) for k, v in lost.items()})
    print("Precheck, missing photos", {k: len(v) for k, v in lost.items()}, flush=True)
    if any(lost.values()):
        raise FileNotFoundError(f"Missing evaluation inputs: { {k: v[:3] for k, v in lost.items() if v} }")


def text_record(query: Row, paths: dict[str, str], plain: bool) -> Any:
    from src.data.query_normalizer import QueryNormalizer
    from src.pipeline.stages import Stage1Record

    n = QueryNormalizer(natural_references=plain).normalize(query["modification_text"])
    refs = query["reference_ids"]
    return Stage1Record(query["query_id"], refs, [paths[i] for i in refs], n.canonical_text, list(n.removed_concepts),
                        len(refs) > 1, n.has_negation, n.is_swap_or_remove, [], [], [], [])


def val_folder(val: Row, paths: dict[str, str], folder: Path) -> Any:
    """The validation set as the shared loader reads it, with the mounted photo paths."""
    from src.data.cirr_dataset import CIRRDataset

    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "corpus_val.json", [{"image_id": i, "image_path": paths[i]} for i in val["gallery"]])
    save(folder / "queries_val.json", [q | {"reference_paths": [paths[i] for i in q["reference_ids"]]} for q in val["queries"]])
    data = CIRRDataset(folder, split="val", for_training=False)
    if (len(data.queries), len(data.corpus)) != (1403, 62434):
        raise ValueError(f"Unexpected validation set: {len(data.queries)} queries, {len(data.corpus)} photos")
    return data


def shortlist(folders: dict[str, Path], pack: Path, expected: str, scratch: Path, out: Path) -> None:
    import torch
    import yaml

    from embed_lora import Validation, encode_all
    from src.models.backbones import l2_normalize
    from wemm_data import MODEL, check_release
    from wemm_trial import WeMMBackbone, check_card, cut_embedder, parameters

    cfg, depth = yaml.safe_load((CONFIGS / EMBEDDER).read_bytes()), settings()["evaluation"]["depth"]
    val = open_pack(pack, expected)["val"]
    paths = unpack_photos(val["files"], folders, scratch / "photos")
    data = val_folder(val, paths, scratch / "val")
    check_release(folders["wemm"] / MODEL, cfg["embedder"])
    backbone = WeMMBackbone(folders["wemm"] / MODEL, cfg["embedder"])
    if parameters(backbone.torch_module) != cfg["embedder"]["parameters"]:
        raise ValueError("Unexpected WeMM size")
    backbone.instruction = cfg["embedder"]["query_instructions"][cfg["wording"]]
    report: Row = {"card_cosines": check_card(backbone, cfg["embedder"]["card"]), "vocabulary": cut_embedder(backbone, data, cfg),
                   "embedder_parameters": parameters(backbone.torch_module), "wording": cfg["wording"], "depth": depth}
    stored = {q["query_id"]: text_record(q, paths, plain=False) for q in val["queries"]}
    view = Validation(data, stored, {})
    batch, started = cfg["embed_batch"], time.monotonic()
    view.gallery = torch.as_tensor(l2_normalize(encode_all("Gallery", backbone.encode_images, view.paths, batch)), device="cuda")
    report["gallery_seconds"] = round(time.monotonic() - started, 1)
    names = list(dict.fromkeys(p for q in data.queries for p in q.reference_paths))
    vectors = l2_normalize(encode_all("References", backbone.encode_images, names, batch))
    view.references = {p: torch.as_tensor(v, device="cuda") for p, v in zip(names, vectors, strict=True)}
    asked = [(q.reference_paths, q.modification_text) for q in data.queries]
    records = view.search(l2_normalize(encode_all("Queries", backbone.encode_queries, asked, batch)), depth)
    with (out / RECORDS).open("w", encoding="utf-8") as stream:
        for r in records:
            row = json.loads(r.to_json())
            row.pop("reference_paths"), row.pop("candidate_paths")
            stream.write(json.dumps(row) + "\n")
    metrics = view.measure([r.candidate_ids for r in records])[0]
    report |= dict(queries=len(records), records_sha256=sha(out / RECORDS), stage1=metrics, val_sha256=val["sha256"],
                   eval_pack_sha256=expected, valid_for_submission=False)
    save(out / "shortlist.json", report)
    print("WeMM", json.dumps(metrics["all"]), flush=True)


class Lists:
    """The frozen WeMM lists with both texts, plus labels and metrics."""

    def __init__(self, val: Row, paths: dict[str, str], lines: list[str], scratch: Path) -> None:
        import yaml

        from embed_lora import Validation
        from src.pipeline.stages import Stage1Record

        data = val_folder(val, paths, scratch / "val")
        rows = {r["query_id"]: r for r in map(json.loads, lines)}
        fusion = yaml.safe_load((CONFIGS / "shared_qwen_lora_v10_d100.yaml").read_bytes())["fusion"]
        self.records: dict[bool, list[Any]] = {}
        for plain in (False, True):
            self.records[plain] = []
            for q in val["queries"]:
                base, row = text_record(q, paths, plain), rows[q["query_id"]]
                if row["reference_ids"] != q["reference_ids"] or len(set(row["candidate_ids"])) != settings()["evaluation"]["depth"]:
                    raise ValueError(f"Invalid WeMM list {q['query_id']}")
                for name in ("candidate_ids", "stage1_scores", "max_ref_sims"):
                    setattr(base, name, row[name])
                base.candidate_paths = [paths[i] for i in row["candidate_ids"]]
                self.records[plain].append(Stage1Record.from_json(base.to_json()))
        self.view = Validation(data, {r.query_id: r for r in self.records[False]}, fusion)
        self.changed = {a.query_id for a, b in zip(self.records[False], self.records[True], strict=True) if a.canonical_text != b.canonical_text}

    def result(self, scores: dict[tuple[str, str], float], plain: bool) -> tuple[Row, np.ndarray]:
        self.view.p_yes = scores
        return self.view.measure(self.view.fuse(self.records[plain], settings()["evaluation"]["depth"]))


def needed(val: Row, lines: list[str]) -> dict[str, list[str]]:
    """Places of the photos that a reranker reads. The other gallery photos keep a path that is never opened."""
    used = {i for r in map(json.loads, lines) for i in (*r["reference_ids"], *r["candidate_ids"])}
    return {i: val["files"][i] for i in sorted(used)}


def load_reranker(adapter: Path, expected: tuple[str, str]) -> Any:
    """The original 2B reranker with one frozen adapter and the cut vocabulary of the final pipeline."""
    import yaml

    from src.models.reranker import CrossModalReranker
    from wemm_trial import cut_reranker, parameters

    s = yaml.safe_load((CONFIGS / "shared_qwen_lora_v10_d100.yaml").read_bytes())["reranker"]
    model = CrossModalReranker(s["model_name"], dtype=s["dtype"], batch_size=s["batch_size"], allow_fallback=False, instruction=s["instruction"],
                               min_pixels=s["min_pixels"], max_pixels=s["max_pixels"], revision=s["revision"])
    if model.using_fallback:
        raise RuntimeError("Expected the real 2B reranker")
    model.attach_adapter(dict(path=str(adapter), sha256=expected[0], config_sha256=expected[1], parameters=s["adapter"]["parameters"]))
    model.torch_module.requires_grad_(False).eval()
    rows = cut_reranker(model)
    cfg = yaml.safe_load((CONFIGS / EMBEDDER).read_bytes())
    total = parameters(model.torch_module) + WEMM_PARAMETERS
    if len(rows) != cfg["vocabulary"]["reranker"] or total != cfg["total_parameters"]:
        raise RuntimeError(f"Unexpected size after the cut: {len(rows)} rows, {total} parameters")
    return model


def score(name: str, model: Any, jobs: list[tuple[Any, list[int]]], scratch: Path, log: Path, deadline: float,
          keep: Any = None) -> tuple[dict[tuple[str, str], float], bool]:
    """V10 and V11 share this scorer. Every finished query is written at once. Returns the scores and whether all are done."""
    import yaml

    from embed_lora import Reranker

    cfg = yaml.safe_load((CONFIGS / EMBEDDER).read_bytes())["scorer"]
    reranker = Reranker(SimpleNamespace(reranker=model), cfg, scratch, log.parent)
    found, started, total = {}, time.monotonic(), sum(len(rows) for _, rows in jobs)
    with log.open("a", encoding="utf-8") as stream:
        for at in range(0, len(jobs), 8):
            if time.monotonic() > deadline:
                print(f"{name}: stopped at the time limit, {len(found)}/{total} pairs", flush=True)
                return found, False
            if keep is not None:
                keep(jobs[at:at + 8])
            fresh = reranker.score(jobs[at:at + 8])
            found |= fresh
            stream.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in fresh.items())
            stream.flush()
            if at // 8 % 20 == 0:
                print(f"{name}: {len(found)}/{total} pairs in {time.monotonic() - started:.0f}s", flush=True)
    print(f"{name}: {total} pairs in {time.monotonic() - started:.0f}s", flush=True)
    return found, True


def everything(records: list[Any]) -> list[tuple[Any, list[int]]]:
    return [(r, list(range(len(r.candidate_ids)))) for r in records]


def lists_for(folders: dict[str, Path], pack: Path, expected: str, records: Path, scratch: Path) -> Lists:
    val, lines = open_pack(pack, expected)["val"], records.read_text(encoding="utf-8").splitlines()
    paths = {i: f"/unused/{i}" for i in val["files"]} | unpack_photos(needed(val, lines), folders, scratch / "photos")
    return Lists(val, paths, lines, scratch)


def validate(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float) -> None:
    summary, lists_report = read(trained / "summary.json"), read(out / "shortlist.json")
    if summary["status"] not in ("full_epoch", "time_truncated"):
        print("Validation skipped: training ended as", summary["status"], flush=True)
        return
    if lists_report["eval_pack_sha256"] != expected or sha(out / RECORDS) != lists_report["records_sha256"]:
        raise ValueError("Changed WeMM lists")
    if lists_report["embedder_parameters"] != WEMM_PARAMETERS:
        raise ValueError("Unexpected WeMM size after the cut")
    lists = lists_for(folders, pack, expected, out / RECORDS, scratch)
    model = load_reranker(trained / ADAPTER, (summary["adapter_sha256"], summary["config_sha256"]))
    # One checkpoint and fixed settings: nothing is chosen from these scores, so a slow run may still report PinPoint.
    save(out / LOCK, dict(locked=True, adapter_sha256=summary["adapter_sha256"], config_sha256=summary["config_sha256"]))
    scores, done = score("V11 validation", model, everything(lists.records[True]), scratch, out / "p_yes_v11.jsonl", deadline)
    if not done:
        print("Validation incomplete: no metric is reported", flush=True)
        return
    metrics = lists.result(scores, True)[0]
    save(out / "validation.json", dict(v11=metrics, wemm=lists_report["stage1"], records_sha256=lists_report["records_sha256"],
                                       adapter_sha256=summary["adapter_sha256"], training=summary["status"], queries=1403, depth=settings()["evaluation"]["depth"],
                                       fallback_mode=False, valid_for_submission=False))
    print("Validation V11", {g: v["Overall_Score"] for g, v in metrics.items()}, flush=True)


def pinpoint(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float) -> None:
    """Report only. The checkpoint and every setting were locked before this step."""
    from embed_lora_pinpoint import unpack
    from src.data.query_normalizer import QueryNormalizer
    from src.pipeline.stages import Stage1Record

    lock_file = out / LOCK
    if not lock_file.is_file() or read(lock_file).get("locked") is not True:
        print("PinPoint skipped: the checkpoint is not locked", flush=True)
        return
    lock, sample = read(lock_file), open_pack(pack, expected)["sample"]
    images, rename = scratch / "report_photos", QueryNormalizer(natural_references=True)
    records = []
    for row in sample["records"]:
        local = {key: [str(images / f"{i}.jpg") for i in row[ids]] for key, ids in
                 (("reference_paths", "reference_ids"), ("candidate_paths", "candidate_ids"))}
        record = Stage1Record.from_json(json.dumps(row | local))
        record.canonical_text = rename.normalize(record.canonical_text).canonical_text if "[REF" in record.canonical_text else record.canonical_text
        records.append(record)
    if len(records) != 1000 or any(len(set(r.candidate_ids)) != 100 for r in records):
        raise ValueError("Unexpected PinPoint sample")
    folder = out / "pinpoint_1000_DO_NOT_SUBMIT"
    folder.mkdir(parents=True, exist_ok=True)
    model = load_reranker(trained / ADAPTER, (lock["adapter_sha256"], lock["config_sha256"]))

    def fetch(jobs: list[tuple[Any, list[int]]]) -> None:
        unpack(folders["mirror"] / "images", {i for r, _ in jobs for i in (*r.reference_ids, *r.candidate_ids)}, images)

    started = time.monotonic()
    scores, done = score("PinPoint 1000", model, everything(records), scratch, folder / "p_yes.jsonl", deadline, fetch)
    save(folder / "run.json", dict(purpose="Report of a checkpoint locked before this step", complete=done, pairs=len(scores),
                                   adapter_sha256=lock["adapter_sha256"], labels_read=False,
                                   shortlist_sha256=sample["source_sha256"], minutes=round((time.monotonic() - started) / 60, 1),
                                   valid_for_submission=False))
    shutil.rmtree(images, ignore_errors=True)


def main(stage: str, folders: dict[str, str], pack: str, expected: str, trained: str, scratch: str, out: str, start: float) -> None:
    import torch

    torch.set_num_threads(4)
    cfg, places = settings(), {k: Path(v) for k, v in folders.items()}
    work, output = Path(scratch), Path(out)
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    stop = lambda minutes: start + 60 * minutes
    if stage == "precheck":
        precheck(places, Path(pack), expected, output)
    elif stage == "shortlist":
        shortlist(places, Path(pack), expected, work, output)
    elif stage == "validate":
        validate(places, Path(pack), expected, Path(trained), work, output, stop(cfg["val_stop_minutes"]))
    elif stage == "pinpoint":
        pinpoint(places, Path(pack), expected, Path(trained), work, output, stop(cfg["pinpoint_stop_minutes"]))
    else:
        raise ValueError(stage)
