"""Evaluation-only 50 + 20 rankings for voting clusters and queries excluded from voting.

The notebook reads query columns only. Every rule is fixed here before the run, and nothing is chosen from the scores (DR-02).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from lora_data import Row, save, sha
from round_scores import SEARCH as PLAN, fill, shared_queries
from wemm_rounds_eval import FIRST, pair, pulled, shorten

RESULT, SCORES = "rounds_DO_NOT_SUBMIT.json", "rounds_p_yes.jsonl"
TARGET = {1: 650, 2: 350}   # queries by number of photos. Two-photo queries are oversampled, the report weights them back
LIMIT, SEED, OFFSET = 30, 42, 60
SAMPLE_SHA = "fded513d81f7c94391a91ba3e1fa3df676f4d40a6b549ae249aa00e949965bc9"
SHARED_SHA = "4f9b9a7ff1cd67884d0ddff0e046c0d6d0a95303e242656489aac909b11eae36"


def clusters(rows: list[Row]) -> dict[tuple[str, ...], list[str]]:
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for row in rows:
        groups[tuple(row["reference_ids"])].append(row["query_id"])
    return dict(groups)


def select(rows: list[Row]) -> list[str]:
    """Whole clusters in a random order until the target is reached. Photos shared by more than LIMIT queries are left out."""
    groups = clusters(rows)
    used = Counter(i for row in rows for i in row["reference_ids"])
    rng, chosen = np.random.default_rng(SEED), []
    for count, target in TARGET.items():
        keys = sorted(k for k, ids in groups.items() if len(k) == count and len(ids) <= LIMIT and (count > 1 or used[k[0]] <= LIMIT))
        found: list[str] = []
        for n in rng.permutation(len(keys)):
            if len(found) >= target:
                break
            found += groups[keys[n]]
        if len(found) < target:
            raise ValueError(f"Too few clusters with {count} photos")
        chosen += found
    return chosen


def digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def vote(rankings: dict[str, list[str]], groups: list[list[str]]) -> dict[str, list[str]]:
    """Each wording adds w / (OFFSET + rank), where w is the overlap (Jaccard) of its list with the list of the query."""
    result = {}
    for ids in groups:
        sets = {q: set(rankings[q]) for q in ids}
        for q in ids:
            total: Counter[str] = Counter()
            for other in ids:
                weight = len(sets[q] & sets[other]) / len(sets[q] | sets[other])
                if weight:
                    for n, image in enumerate(rankings[other], 1):
                        total[image] += weight / (OFFSET + n)
            result[q] = [image for image, _ in total.most_common(len(rankings[q]))]
    return result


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
    if mode not in ("clusters", "shared"):
        raise ValueError(mode)
    for name, files in checks.items():
        pair.check_files(folders[name], files)
    cfg, fusion = settings(), shared()["fusion"]
    release = {r["query_id"]: r for r in pair.release_queries(folders["mirror"] / "pinpoint/pinpoint_licensed.parquet")}
    all_rows = list(release.values())
    ids = select(all_rows) if mode == "clusters" else shared_queries(all_rows, LIMIT)
    expected = SAMPLE_SHA if mode == "clusters" else SHARED_SHA
    if digest(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError("Another sample")
    rows, images, shards = [release[q] for q in ids], work / "photos", folders["mirror"] / "images"
    names = list(dict.fromkeys(i for r in rows for i in r["reference_ids"]))
    paths = {i: str(images / f"{i}.jpg") for i in names}
    unpack(shards, set(names), images)
    records = [pair.text_record(r, paths, plain=True) for r in rows]
    texts = [r["modification_text"] for r in rows]
    print("Queries", len(ids), "reference photos", len(names), flush=True)

    # Vectors: the photos with the original WeMM, the sentences with V2-D.
    backbone, _ = load_wemm(folders["wemm"])
    seen = l2_normalize(encode_all("Reference photos", backbone.encode_images, [paths[i] for i in names], cfg["embed_batch"]))
    del backbone
    gc.collect()
    torch.cuda.empty_cache()
    store = folders["v2d"] / pair.VECTORS
    kept = read(store / "ids.json")
    old = {i: n for n, i in enumerate(kept["references"])}
    both = [i for i in names if i in old]
    known = np.load(store / "references.npy")[[old[i] for i in both]]
    photo_cosine = pair.check_vectors(seen[[names.index(i) for i in both]], known, "Reference photos")
    adapter, strength = pair.ADAPTER.split("@")
    asked = [(r.reference_paths, t) for r, t in zip(records, texts, strict=True)]
    base = pair.lora_queries(folders, folders["v2d"] / "lora", adapter, [float(strength)], asked)[pair.ADAPTER]
    stored = set(kept["queries"])
    gc.collect()
    torch.cuda.empty_cache()
    np.savez_compressed(out / "rounds_vectors.npz", ids=np.asarray(ids), base=base)

    gallery = np.load(store / "gallery.npy").astype(np.float32)
    if len(gallery) != len(kept["gallery"]):
        raise ValueError("Incomplete gallery vectors")
    references = dict(zip([paths[i] for i in names], torch.as_tensor(seen, dtype=torch.float32, device=pair.DEVICE), strict=True))
    view = pair.Gallery(kept["gallery"], [str(images / f"{i}.jpg") for i in kept["gallery"]],
                        torch.as_tensor(gallery, device=pair.DEVICE), references, records)
    prior = folders["report"] / "pinpoint_DO_NOT_SUBMIT"
    view.p_yes = (pair.read_scores(folders["v12d"] / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl")
                  | pair.read_scores(folders["pair"] / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl")
                  | pair.read_scores(prior / "p_yes_pinpoint.jsonl"))
    control = {r["query_id"]: r["ranking"] for r in map(json.loads, (prior / "sample1000_round.jsonl").read_text().splitlines())}
    log = out / SCORES
    log.write_text("", encoding="utf-8")
    report: Row = dict(plan=PLAN, inputs=checks, queries={r["query_id"]: r["reference_ids"] for r in rows},
                       photo_cosine=photo_cosine, parameters=total_parameters("lora", cfg), gpu=torch.cuda.get_device_name(),
                       labels_read=False, fallback_mode=False, valid_for_submission=False, complete=False)
    scorer = pair.open_v12d(folders, work, work / "scores")

    def ranked(r: Any) -> list[str]:
        return [c.image_id for c in fuse_record(r, {i: view.p_yes[r.query_id, i] for i in r.candidate_ids}, fusion, 50)]

    first = shorten(Validation.search(view, base, FIRST), FIRST)
    trial = [r for r in first if r.query_id in stored]
    unpack(shards, {i for r in trial for i in r.candidate_ids}, images)
    report["mean_gap"] = pair.check_scorer(scorer, trial, view.p_yes, cfg["max_score_gap"])
    fresh = fill(view, first, scorer, shards, images, log, "base/50")
    final = pulled(view, first, base, PLAN["pull"])["original"]
    fresh += fill(view, final, scorer, shards, images, log, "base/20")
    rankings = {r.query_id: ranked(r) for r in final}
    if set(rankings) != set(ids) or any(len(set(v)) != 50 for v in rankings.values()):
        raise ValueError("Incomplete rankings")
    shared_ids = [q for q in ids if q in control]
    same = float(np.mean([len(set(rankings[q][:10]) & set(control[q][:10])) / 10 for q in shared_ids]))
    report["control"] = dict(queries=len(shared_ids), top10_overlap=round(same, 4),
                             identical=sum(rankings[q] == control[q] for q in shared_ids))
    if not shared_ids or same < 0.95:
        raise RuntimeError("The earlier 50 + 20 run is not reproduced")
    report.update(rankings=rankings, new_pairs=fresh, complete=True, scores_sha256=sha(log),
                  seconds=round(time.monotonic() - start, 1), candidates={
                      r.query_id: [r.candidate_ids, r.stage1_scores, r.max_ref_sims] for r in final})
    save(out / RESULT, report)
