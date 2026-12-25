"""Second 8B pass on Kaggle: score the photos that the Stage 1 embedder itself confuses with the target.

The pinned embedder ranks the whole train gallery for every train query. The 8B teacher then scores what is
still missing, most useful pairs first: known matches and released negatives, the three closest photos,
then photos four and five. The run stops at its time limit and resumes from an earlier output of the same pack.
"""

from __future__ import annotations

import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from zipfile import ZipFile

import cir_s1_mining as s1
from cir_labels_core import file_hash
from src.data.schemas import DatasetSplitGuard

SCORES, RANKS, NEAREST, STATUS = "round2_scores.jsonl", "embed_ranks.jsonl", "nearest_100.npy", "round2_status.json"
BASE = "cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train"
PACKS = {"round1": "embed_teacher_input.bin", "supplement": "fashioniq-addition.bin"}
FILL, NEAR, FAR = 0, 1, 2
INPUT = Path("/kaggle/input")
Row = dict[str, Any]


def find_inputs(root: Path, archive: str) -> dict[str, Any]:
    """Walk the mount once, without listing the photo folders next to the train snapshot."""
    found: dict[str, list[Path]] = {k: [] for k in ("base", "models", "teacher", "wheels", "manifest", "previous", *PACKS)}
    names = {archive: "manifest", STATUS: "previous", **{name: key for key, name in PACKS.items()}}
    for folder, dirs, files in os.walk(root):
        here = Path(folder)
        if BASE in dirs:
            found["base"].append(here / BASE)
            dirs.clear()
        if here.name == "shared_qwen_inputs" and "manifest.json" in files:
            found["models"].append(here)
        if here.name == "cirr_mining_inputs":
            if "wheels" in dirs:
                found["wheels"].append(here / "wheels")
            if "model_manifest.json" in files and json.loads((here / "model_manifest.json").read_bytes())["model"] == s1.RERANKER_MODEL:
                found["teacher"].append(here)
        for name in names.keys() & set(files):
            found[names[name]].append(here / name)
    wrong = {k: v for k, v in found.items() if len(v) != 1 and k not in ("previous", "wheels")}
    if wrong or not found["wheels"]:
        raise RuntimeError(f"Expected one copy of every input: {wrong or found}")
    return {k: v if k in ("previous", "wheels") else v[0] for k, v in found.items()}


def install(wheels: list[Path]) -> None:
    links = [arg for path in wheels for arg in ("--find-links", str(path))]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--disable-pip-version-check", *links, "-q",
                           "transformers==4.57.6", "accelerate==1.12.0", "faiss-cpu==1.12.0", "qwen-vl-utils==0.0.14",
                           "sentencepiece==0.2.1"])


def check_manifest(data: Row, query_count: int) -> None:
    """Refuse a pack that is repeated, incomplete or not made of train queries."""
    queries, files = data["queries"], data["files"]
    if len(queries) != query_count or len({q["query_id"] for q in queries}) != query_count:
        raise ValueError("Unexpected query roster")
    if len(set(data["gallery_ids"])) != len(data["gallery_ids"]):
        raise ValueError("Repeated gallery photo")
    needed = set(data["gallery_ids"]) | {i for q in queries for k in ("reference_ids", "positive_ids", "released_ids") for i in q[k]}
    if needed - files.keys():
        raise ValueError("The pack does not place every photo")
    for pack, name in files.values():
        if pack not in ("base", *PACKS) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unexpected photo location: {pack} {name}")
    for q in queries:
        if q["split"] != "train" or not q["modification_text"] or not q["reference_ids"] or not q["positive_ids"]:
            raise ValueError(f"Unexpected query: {q['query_id']}")
        if not set(q["positive_ids"]) <= set(data["gallery_ids"]):
            raise ValueError(f"Target outside the gallery: {q['query_id']}")


def stable(query_id: str) -> str:
    return sha256(query_id.encode()).hexdigest()


def choose_queries(queries: list[Row], ranks: dict[str, Row], quota: int, solved_by_text: int) -> list[Row]:
    """Keep every query outside CIRR. From CIRR, drop queries that the sentence alone already solves."""
    cirr = [q for q in queries if q["source"] == "CIRR" and ranks[q["query_id"]]["text_rank"] > solved_by_text]
    cirr.sort(key=lambda q: (not set(q["positive_ids"]) & set(q["scored_ids"]), stable(q["query_id"])))
    return [q for q in queries if q["source"] != "CIRR"] + cirr[:quota]


def plan(queries: list[Row], ranks: dict[str, Row], near: int, far: int) -> list[tuple[int, Row, list[str]]]:
    """List the missing pairs. Every phase mixes the sources, so an early stop hurts all of them alike."""
    jobs = []
    for q in queries:
        done = set(q["scored_ids"]) | set(q["reference_ids"])
        close = [i for i in ranks[q["query_id"]]["nearest"] if i not in {*q["reference_ids"], *q["positive_ids"]}][:far]
        for phase, ids in ((FILL, [*q["positive_ids"], *q["released_ids"]]), (NEAR, close[:near]), (FAR, close[near:])):
            missing = [i for i in dict.fromkeys(ids) if i not in done]
            done.update(missing)
            if missing:
                jobs.append((phase, q, missing))
    return sorted(jobs, key=lambda job: (job[0], stable(job[1]["query_id"])))


def rank_gallery(joint: Any, text: Any, gallery: Any, gallery_ids: list[str], queries: list[Row], device: str
                 ) -> tuple[dict[str, Row], Any]:
    """Rank of the best target for the full query and for its sentence alone, and the closest photos."""
    import numpy as np
    import torch

    place = {i: n for n, i in enumerate(gallery_ids)}
    photos = torch.as_tensor(gallery, device=device)
    ranks, nearest = {}, np.full((len(queries), 100), -1, dtype=np.int32)
    for start in range(0, len(queries), 256):
        part = queries[start:start + 256]
        scores = [torch.as_tensor(v[start:start + 256], device=device) @ photos.T for v in (joint, text)]
        for n, q in enumerate(part):
            refs = [place[i] for i in q["reference_ids"] if i in place]
            targets = [place[i] for i in q["positive_ids"]]
            found = []
            for table in scores:
                row = table[n]
                row[refs] = -2.0
                found.append(int((row > row[targets].max()).sum()) + 1)
            top = scores[0][n].topk(min(100, len(gallery_ids)))
            ids = [k for k, v in zip(top.indices.tolist(), top.values.tolist()) if v > -2.0]
            nearest[start + n, :len(ids)] = ids
            ranks[q["query_id"]] = {"query_id": q["query_id"], "source": q["source"], "target_rank": found[0],
                                    "text_rank": found[1], "nearest": [gallery_ids[k] for k in ids[:20]],
                                    "cosine": [round(v, 5) for v in top.values.tolist()[:20]]}
    return ranks, nearest


def embed(data: Row, paths: dict[str, str], bundle: Path, config: Row) -> tuple[dict[str, Row], Any]:
    import base64
    import numpy as np
    import torch
    from src.models.shared_qwen import EMBEDDING_MODEL, EMBEDDING_REVISION, QwenEmbeddingBackbone

    folder = bundle / "hub" / ("models--" + EMBEDDING_MODEL.replace("/", "--")) / "snapshots" / EMBEDDING_REVISION
    entry = json.loads((bundle / "manifest.json").read_bytes())[EMBEDDING_MODEL]
    if entry["revision"] != EMBEDDING_REVISION or any((folder / n).stat().st_size != size for n, size in entry["files"].items()):
        raise RuntimeError("Incomplete embedder checkpoint")

    class Mounted(QwenEmbeddingBackbone):
        model_name = str(folder)

    model = Mounted({**config["retriever"], "image_loader_workers": 16})
    if sum(p.numel() for p in model.torch_module.parameters()) != QwenEmbeddingBackbone.declared_params:
        raise RuntimeError("Unexpected embedder size")
    # The final index was built with another transformers version, so compare a few stored vectors first.
    known = data["check_vectors"]
    stored = np.stack([np.frombuffer(base64.b64decode(v), dtype=np.float16).astype(np.float32) for v in known.values()])
    cosine = (model.encode_images([paths[i] for i in known], 8) * stored).sum(1) / np.linalg.norm(stored, axis=1)
    print(f"Embedder check: lowest cosine to the stored index {cosine.min():.4f}", flush=True)
    if cosine.min() < config["min_cosine"]:
        raise RuntimeError("The embedder does not reproduce the stored index")
    # Try every kind of query now: a failure after the gallery pass would waste GPU time.
    samples = {len(q["reference_ids"]): q for q in data["queries"]}.values()
    trial = model.encode_queries([(refs, q["modification_text"]) for q in samples
                                  for refs in ([paths[i] for i in q["reference_ids"]], [])], 4)
    if trial.shape != (2 * len(samples), stored.shape[1]) or not np.isfinite(trial).all():
        raise RuntimeError("Invalid query vectors")

    def timed(name: str, values: list, encode: Any) -> Any:
        started, parts = time.monotonic(), []
        for start in range(0, len(values), 4096):
            parts.append(encode(values[start:start + 4096], config["embed_batch"]))
            print(f"{name}: {min(start + 4096, len(values))}/{len(values)} in {time.monotonic() - started:.0f}s", flush=True)
        return np.concatenate(parts)

    queries = data["queries"]
    gallery = timed("Gallery", [paths[i] for i in data["gallery_ids"]], model.encode_images)
    joint = timed("Queries", [([paths[i] for i in q["reference_ids"]], q["modification_text"]) for q in queries], model.encode_queries)
    text = timed("Sentences", [([], q["modification_text"]) for q in queries], model.encode_queries)
    ranks, nearest = rank_gallery(joint, text, gallery, data["gallery_ids"], queries, "cuda")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ranks, nearest


def read_rows(path: Path) -> list[Row]:
    """Read finished rows. A run that stopped mid-write leaves one broken last line."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def previous_rows(paths: list[Path], archive_sha256: str) -> list[Row]:
    found = [(status["pairs"], str(path)) for path in paths
             if (status := json.loads(path.read_bytes())).get("archive_sha256") == archive_sha256 and not status["fallback_mode"]]
    return read_rows(Path(max(found)[1]).parent / SCORES) if found else []


def run(config: Row, inputs: dict[str, Any], started: float) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch
    from src.models.reranker import CrossModalReranker

    torch.set_num_threads(4)
    if file_hash(inputs["manifest"]) != config["archive_sha256"]:
        raise ValueError("Unexpected pack")
    for name in ("base", "manifest", *PACKS):
        DatasetSplitGuard.assert_trainable("Embed teacher round 2", inputs[name])
    with ZipFile(inputs["manifest"]) as archive:
        data = json.loads(archive.read("manifest.json"))
    check_manifest(data, config["query_count"])
    DatasetSplitGuard.assert_no_eval_overlap("Embed teacher round 2", data["files"])
    work = Path("/kaggle/temp/embed_teacher_round2")
    for pack in PACKS:
        with ZipFile(inputs[pack]) as archive:
            archive.extractall(work / pack, sorted({name for where, name in data["files"].values() if where == pack}))
    roots = {"base": inputs["base"].parent, **{pack: work / pack for pack in PACKS}}
    paths = {i: str(roots[pack] / name) for i, (pack, name) in data["files"].items()}
    with ThreadPoolExecutor(max_workers=32) as pool:
        lost = [i for i, there in zip(paths, pool.map(os.path.isfile, paths.values()), strict=True) if not there]
    if lost:
        raise FileNotFoundError(f"{len(lost)} photos are missing, first {lost[:3]}")
    print(f"{len(data['queries'])} queries and {len(paths)} photos ready at {time.monotonic() - started:.0f}s", flush=True)

    output = Path("/kaggle/working/embed_teacher_round2")
    output.mkdir(parents=True, exist_ok=True)
    ranks, nearest = embed(data, paths, inputs["models"], config)
    np.save(output / NEAREST, nearest)
    (output / RANKS).write_text("".join(json.dumps(ranks[q["query_id"]]) + "\n" for q in data["queries"]), encoding="utf-8")
    chosen = choose_queries(data["queries"], ranks, config["cirr_quota"], config["solved_by_text"])
    jobs = plan(chosen, ranks, config["near"], config["far"])
    totals = [sum(len(ids) for phase, _, ids in jobs if phase == p) for p in (FILL, NEAR, FAR)]
    print(f"{len(chosen)} queries, missing pairs by phase {totals}, embedder done at {time.monotonic() - started:.0f}s", flush=True)

    entry = json.loads((inputs["teacher"] / "model_manifest.json").read_bytes())
    snapshot = inputs["teacher"] / "checkpoint"
    if entry["revision"] != s1.RERANKER_REVISION or any((snapshot / n).stat().st_size != size for n, size in entry["files"].items()):
        raise RuntimeError("Incomplete teacher checkpoint")
    reranker = CrossModalReranker(str(snapshot), dtype=s1.PRECISION, batch_size=config["rerank_batch"], allow_fallback=False)
    audit = s1.audit_model("offline_mining_reranker", s1.RERANKER_MODEL, reranker.license_name,
                           s1.RERANKER_DECLARED_PARAMS, reranker.torch_module)
    if reranker.using_fallback:
        raise RuntimeError("Expected the real 8B teacher")

    def score(query: Row, ids: list[str]) -> list[float]:
        values = [float(v) for v in reranker.score_candidates([paths[i] for i in query["reference_ids"]],
                                                              query["modification_text"], [paths[i] for i in ids])]
        if len(values) != len(ids) or not all(0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid scores: {query['query_id']}")
        return values

    by_id = {q["query_id"]: q for q in data["queries"]}
    gaps = [abs(a - b) for item in data["check_scores"]
            for a, b in zip(score(by_id[item["query_id"]], item["candidate_ids"]), item["scores"], strict=True)]
    print(f"Teacher check: mean gap to earlier scores {np.mean(gaps):.4f}, largest {max(gaps):.4f}", flush=True)
    if np.mean(gaps) > config["max_score_gap"]:
        raise RuntimeError("New scores would not match the earlier ones")

    rows = previous_rows(inputs["previous"], config["archive_sha256"])
    done = {(r["query_id"], i) for r in rows for i in r["candidate_ids"]}
    left = [(phase, q, ids) for phase, q, wanted in jobs if (ids := [i for i in wanted if (q["query_id"], i) not in done])]
    pairs, finished = sum(len(r["candidate_ids"]) for r in rows), 0

    def save_status() -> None:
        (output / STATUS).write_text(json.dumps({
            "archive_sha256": config["archive_sha256"], "queries": len(chosen), "pairs_by_phase": totals, "pairs": pairs,
            "jobs_left": len(left) - finished, "complete": finished == len(left), "reranker_model": s1.RERANKER_MODEL,
            "reranker_revision": s1.RERANKER_REVISION, "reranker_parameters": audit["total_parameters"],
            "embedder": config["retriever"]["backbone_name"], "embedder_revision": config["retriever"]["revision"],
            "fallback_mode": reranker.using_fallback, "teacher_only": True, "valid_for_submission": False,
            "score_gap": round(float(np.mean(gaps)), 5), "seconds": round(time.monotonic() - started, 1)}, indent=1), encoding="utf-8")

    with (output / SCORES).open("w", encoding="utf-8", buffering=1) as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
        save_status()
        for phase, query, ids in left:
            if time.monotonic() - started > config["time_limit_seconds"]:
                print("Time limit reached. The least useful pairs are left out.", flush=True)
                break
            stream.write(json.dumps({"query_id": query["query_id"], "source": query["source"], "phase": phase,
                                     "modification_text": query["modification_text"], "candidate_ids": ids,
                                     "scores": score(query, ids)}) + "\n")
            finished += 1
            pairs += len(ids)
            if finished % 200 == 0:
                save_status()
                print(f"Phase {phase}: {finished}/{len(left)} jobs, {pairs} pairs at {time.monotonic() - started:.0f}s", flush=True)
    save_status()
    print((output / STATUS).read_text(encoding="utf-8"), flush=True)
