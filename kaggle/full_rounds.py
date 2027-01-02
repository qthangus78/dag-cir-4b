"""The 50 + 20 search of V2-D with V12-D on the PinPoint queries that have no ranking yet, in two parts.

Same settings as the earlier runs, so all rankings can be joined into one list of 7,635 queries. No label is read (DR-02).
Voting between wordings is a separate local step (`voted`), because it uses other test queries and needs the approval of the TA.
"""
from __future__ import annotations

from collections import Counter
import gc
import json
from pathlib import Path
import time

import numpy as np

from cluster_rounds import LIMIT, clusters, digest, select, vote
from round_scores import SEARCH, fill, shared_queries
from lora_data import Row, save, sha
from wemm_rounds_eval import FIRST, NEW, pair, pulled, shorten

PARTS = 2
CHUNK, CONTROLS = 300, 40   # queries between two saves, and earlier queries that are ranked again as a check
PLAN = dict(SEARCH, parts=PARTS, controls=CONTROLS)
MISSING_SHA = "245cebf845b518741f8d1ee0948ac400381659c7388e700121784a179285bf2f"


def result_name(part: int) -> str:
    return f"full_rounds_part{part}_DO_NOT_SUBMIT.json"


def scores_name(part: int) -> str:
    return f"full_rounds_part{part}_p_yes.jsonl"


def missing(rows: list[Row], sample: list[str]) -> list[str]:
    """Queries outside the 1,000-query sample, the whole-cluster sample and the queries of the widely shared photos."""
    done = {*sample, *select(rows), *shared_queries(rows, LIMIT)}
    return [r["query_id"] for r in rows if r["query_id"] not in done]


def split(rows: list[Row], ids: list[str], part: int) -> list[str]:
    """Clusters stay whole, and each one goes to the part with fewer queries."""
    wanted, parts = set(ids), [[] for _ in range(PARTS)]
    for members in clusters([r for r in rows if r["query_id"] in wanted]).values():
        min(parts, key=len).extend(members)
    return parts[part - 1]


def voted(rankings: dict[str, list[str]], rows: list[Row]) -> dict[str, list[str]]:
    """Vote inside each cluster. Queries whose single photo is used by more than LIMIT queries keep their list."""
    used = Counter(i for r in rows for i in r["reference_ids"])
    groups = [ids for refs, ids in clusters(rows).items() if len(refs) > 1 or used[refs[0]] <= LIMIT]
    return rankings | vote(rankings, groups)


def rank(folders: dict[str, Path], checks: dict[str, dict[str, str]], work: Path, out: Path, *, mode: str) -> None:
    import torch

    from embed_lora import Validation, encode_all
    from embed_lora_pinpoint import unpack
    from lora_data import read
    from src.models.backbones import l2_normalize
    from src.pipeline.stages import fuse_record
    from wemm_lora_plan import settings, shared, total_parameters
    from wemm_lora_train import load_wemm

    start = time.monotonic()
    torch.set_num_threads(4)
    part = int(mode.removeprefix("full"))
    if part not in range(1, PARTS + 1):
        raise ValueError(mode)
    for name, files in checks.items():
        pair.check_files(folders[name], files)
    cfg, fusion = settings(), shared()["fusion"]
    release = {r["query_id"]: r for r in pair.release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")}
    store = folders["v2d"] / pair.VECTORS
    kept = read(store / "ids.json")
    left = missing(list(release.values()), kept["queries"])
    if digest(left) != MISSING_SHA:
        raise ValueError("Other queries")
    todo = split(list(release.values()), left, part)
    checked = kept["queries"][::len(kept["queries"]) // CONTROLS][:CONTROLS]
    ids = checked + todo
    rows, images, shards = [release[q] for q in ids], work / "photos", folders["mirror"] / "images"
    names = list(dict.fromkeys(i for r in rows for i in r["reference_ids"]))
    paths = {i: str(images / f"{i}.jpg") for i in names}
    unpack(shards, set(names), images)
    records = [pair.text_record(r, paths, plain=True) for r in rows]
    print("Part", part, "queries", len(todo), "checks", len(checked), "reference photos", len(names), flush=True)

    # Vectors: the photos with the original WeMM, the sentences with V2-D.
    backbone, _ = load_wemm(folders["wemm"])
    seen = l2_normalize(encode_all("Reference photos", backbone.encode_images, [paths[i] for i in names], cfg["embed_batch"]))
    del backbone
    gc.collect()
    torch.cuda.empty_cache()
    old, place = ({i: n for n, i in enumerate(v)} for v in (kept["references"], names))
    both = [i for i in names if i in old]
    photo_cosine = pair.check_vectors(seen[[place[i] for i in both]], np.load(store / "references.npy")[[old[i] for i in both]], "Reference photos")
    adapter, strength = pair.ADAPTER.split("@")
    vectors = pair.lora_queries(folders, folders["v2d"] / "lora", adapter, [float(strength)],
                                [(r.reference_paths, q["modification_text"]) for r, q in zip(records, rows, strict=True)])[pair.ADAPTER]
    gc.collect()
    torch.cuda.empty_cache()
    np.savez_compressed(out / f"full_rounds_part{part}_vectors.npz", ids=np.asarray(ids), base=vectors)

    gallery = np.load(store / "gallery.npy").astype(np.float32)
    if len(gallery) != len(kept["gallery"]):
        raise ValueError("Incomplete gallery vectors")
    references = dict(zip([paths[i] for i in names], torch.as_tensor(seen, dtype=torch.float32, device=pair.DEVICE), strict=True))
    bank, photos = torch.as_tensor(gallery, device=pair.DEVICE), [str(images / f"{i}.jpg") for i in kept["gallery"]]
    prior = folders["report"] / "pinpoint_DO_NOT_SUBMIT"
    known = (pair.read_scores(folders["v12d"] / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl")
             | pair.read_scores(folders["pair"] / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl")
             | pair.read_scores(prior / "p_yes_pinpoint.jsonl"))
    control = {r["query_id"]: r["ranking"] for r in map(json.loads, (prior / "sample1000_round.jsonl").read_text().splitlines())}
    log = out / scores_name(part)
    log.write_text("", encoding="utf-8")
    report: Row = dict(plan=PLAN, part=part, inputs=checks, queries=todo, photo_cosine=photo_cosine, parameters=total_parameters("lora", cfg),
                       gpu=torch.cuda.get_device_name(), labels_read=False, fallback_mode=False, valid_for_submission=False, complete=False,
                       rankings={}, candidates={}, new_pairs=0)
    scorer = pair.open_v12d(folders, work, work / "scores")
    bounds = [(0, len(checked))] + [(n, min(n + CHUNK, len(ids))) for n in range(len(checked), len(ids), CHUNK)]
    for low, high in bounds:
        view = pair.Gallery(kept["gallery"], photos, bank, references, records[low:high])
        view.p_yes = known if low == 0 else {}
        first = shorten(Validation.search(view, vectors[low:high], FIRST), FIRST)
        if low == 0:
            unpack(shards, {i for r in first for i in r.candidate_ids}, images)
            report["mean_gap"] = pair.check_scorer(scorer, first, known, cfg["max_score_gap"])
        fresh = fill(view, first, scorer, shards, images, log, f"{low}/50")
        final = pulled(view, first, vectors[low:high], PLAN["pull"])[PLAN["cosine"]]
        fresh += fill(view, final, scorer, shards, images, log, f"{low}/20")
        found = {r.query_id: [c.image_id for c in fuse_record(r, {i: view.p_yes[r.query_id, i] for i in r.candidate_ids}, fusion, 50)] for r in final}
        if set(found) != set(ids[low:high]) or any(len(set(v)) != 50 for v in found.values()):
            raise ValueError("Incomplete rankings")
        report["new_pairs"] += fresh
        if low == 0:
            overlap = float(np.mean([len(set(found[q][:10]) & set(control[q][:10])) / 10 for q in checked]))
            report["control"] = dict(queries=len(checked), top10_overlap=round(overlap, 4), identical=sum(found[q] == control[q] for q in checked))
            print("Same top 10 as the earlier 50 + 20 run", report["control"], flush=True)
            if overlap < 0.95:
                raise RuntimeError("The earlier 50 + 20 run is not reproduced")
            continue
        report["rankings"] |= found
        report["candidates"] |= {r.query_id: [r.candidate_ids, r.stage1_scores, r.max_ref_sims] for r in final}
        report["complete"] = high == len(ids)
        report.update(scores_sha256=sha(log), elapsed=round(time.monotonic() - start, 1))
        save(out / result_name(part), report)
        print("Saved", len(report["rankings"]), "/", len(todo), "queries,", report["elapsed"], "seconds", flush=True)
