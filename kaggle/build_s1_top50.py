"""Build both private offline notebooks and their shared roster from the local train snapshots."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_cir_hard_mining import OFFLINE_ENVIRONMENT
from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER, SHARED, assemble_notebook, git, throughput_settings,
)
from cir_labels_core import canonical, digest, rows, write_json
from cir_s1_mining import RERANKER_REVISION, S1_REVISION
from lora_data import Guard, Row, read, sha
from lora_v10_plan import ARCHIVE, SUPPLEMENT, TRAIN

CACHE = ROOT / "artifacts/kaggle/cir-v8-s1/external_teacher"
DATA = ROOT / "data/cir"
# This run is finished. It reads the frozen train sets it was made from. New work reads src/data/cir_train.py.
FROZEN = ROOT / "outputs/data_backup_20261228"
OUT = ROOT / "outputs/s1_top50"
TEACHER = ROOT / "outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2" / ARCHIVE
PACK = ROOT / "outputs/embed_lora/dataset/embed_lora_input.bin"
DATASET = "cs419-s1-top50-roster"
SLUGS = ("cs419-s1-top50-merit", "cs419-s1-top50-mixed")
INPUTS = ("cs419-cir-train-val-v4", "cs419-embed-teacher-input", "cs419-fashioniq-500-core2b-supplement",
          "cs419-embed-lora-input", "cs419-s1-train-30290", DATASET)
ENTRY = OFFLINE_ENVIRONMENT + """
from s1_top50 import run
run(CONFIG, Path("/kaggle/input"), Path("/kaggle/working") / CONFIG["slug"])
"""


def select(train: list[Row], embed: list[Row], old: dict[str, Row], cutoff: int, minimum: float) -> list[list[Row]]:
    merit = [q for q in embed if q["source"] == "MERIT"]
    cirr = [q for q in embed if q["source"] == "CIRR" and q["text_only_rank"] > cutoff]
    fashion = sorted((q for q in embed if q["source"] in ("FashionIQ", "M-FashionIQ")),
                     key=lambda q: (-q["text_only_rank"], -q["base_rank"], q["query_id"]))[:1512]
    legacy = []
    for q in train:
        if q["source"] not in ("OACIRR Fashion", "CIRCO", "LaSCo"):
            continue
        targets = q["original_positive_ids"] if q["source"] == "LaSCo" else q["positive_ids"]
        if any(c["image_id"] in targets and c["rerank_score"] >= minimum for c in old[q["query_id"]]["candidates"]):
            legacy.append(q)
    if (len(cirr) != 3281 or len(fashion) != 1512 or len(merit) != 3426
            or sum(q["origin"] == "embed_v1" for q in merit) != 1929
            or Counter(q["source"] for q in legacy) != {"OACIRR Fashion": 193, "CIRCO": 69, "LaSCo": 48}):
        raise ValueError("Unexpected train snapshot")
    return [merit, cirr + fashion + legacy]


def join_scores(q: Row, scored: list[Row]) -> Row:
    """Recover raw scores that were filtered out when building the embedder labels."""
    known: dict[str, float] = {}
    for row in scored:
        if (row["query_id"] != q["query_id"] or row["modification_text"] != q["modification_text"]
                or row.get("reference_ids", q["reference_ids"]) != q["reference_ids"]
                or row.get("source", q["source"]) != q["source"] or row.get("split", "train") != "train"
                or row.get("fallback_mode", False)):
            raise ValueError(f"Teacher mismatch for {q['query_id']}")
        if "candidates" in row:
            pairs = [(c["image_id"], c["rerank_score"]) for c in row["candidates"]]
        else:
            pairs = list(zip(row["candidate_ids"], row["scores"], strict=True))
        for i, score in pairs:
            if not 0 <= score <= 1 or known.setdefault(i, score) != score:
                raise ValueError(f"Invalid or conflicting score for {q['query_id']}, {i}")
    if not known or any(known.get(i) != v for i, v in zip(q.get("teacher_ids", []), q.get("teacher_scores", []), strict=True)):
        raise ValueError(f"Incomplete score history for {q['query_id']}")
    pool = {"CIRR": "cirr", "MERIT": "expanded", "FashionIQ": "expanded", "M-FashionIQ": "expanded"}.get(q["source"], "legacy")
    return {**{key: q[key] for key in ("query_id", "source", "reference_ids", "modification_text")},
            "split": "train", "pool": pool, "known": known}


def prepare() -> Row:
    for path in (CACHE, TEACHER, FROZEN, FROZEN / "train_embed", ROOT / SUPPLEMENT, PACK, ROOT / "data" / TRAIN):
        Guard.assert_trainable("S1 top 50", path)
    ids = read(CACHE / "gallery_ids.json")
    matrix = CACHE / "gallery_vectors.npy"
    vectors = np.load(matrix, mmap_mode="r")
    meta = read(CACHE / "manifest.json")
    if (len(ids) != len(set(ids)) or vectors.shape != (30290, 4096) or len(ids) != len(vectors)
            or meta["fallback_mode"] or meta["s1_revision"] != S1_REVISION
            or sha(CACHE / "gallery_ids.json") != "44d2a054ddab6d5d5c0390214ef9afdc2654dbceaac9078d5cd907f055266f07"
            or sha(matrix) != "5d5bb5484d3f1b57fcf197a79cb88d6ea2bcdf8bd7d9b3fec9c3e4a64a108807"
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid S1 cache")
    with ZipFile(TEACHER) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["reranker_revision"] != RERANKER_REVISION or manifest["s1_revision"] != S1_REVISION:
            raise ValueError("Teacher revision mismatch")
        with archive.open("reranked_top20.jsonl") as stream:
            old = {q["query_id"]: q for q in map(json.loads, stream)}
    train = read(FROZEN / "queries_train.json")
    embed = read(FROZEN / "train_embed/queries_train.json")
    val = read(DATA / "val/queries_val.json")
    held = {i for q in val for i in q["reference_ids"] + q["positive_ids"]}
    rules = yaml.safe_load((ROOT / "configs/embed_train.yaml").read_bytes())
    cutoff = rules["top50"]["cirr_text_only_cutoff"]
    minimum = rules["positives"]["min_target_score"]
    parts = select(train, embed, old, cutoff, minimum)
    selected = {q["query_id"] for part in parts for q in part}
    if len(selected) != 8529 or selected & {q["query_id"] for q in val}:
        raise ValueError("Duplicate or held-out query")
    history = {k: [old[k]] if k in old else [] for k in selected}
    for path in (ROOT / SUPPLEMENT / "teacher_top20.jsonl", ROOT / "outputs/embed_teacher/output/embed_teacher/teacher_scores.jsonl",
                 ROOT / "outputs/embed_teacher_round2/output/embed_teacher_round2/round2_scores.jsonl"):
        Guard.assert_trainable("Teacher scores", path)
        if path.name != "teacher_top20.jsonl":
            status = read(next(path.parent.glob("*_status.json")))
            if not status["complete"] or status["fallback_mode"] or status["reranker_revision"] != RERANKER_REVISION:
                raise ValueError(f"Invalid teacher source {path}")
        for row in rows(path):
            if row["query_id"] in history:
                history[row["query_id"]].append(row)
    queries = [[join_scores(q, history[q["query_id"]]) for q in part] for part in parts]
    expanded = [c["image_id"] for c in read(FROZEN / "train_embed/corpus_train.json")]
    pools = {"expanded": expanded, "cirr": [i for i in ids if i.startswith("train-")],
             "legacy": [i for i in ids if i not in held]}
    missing = sorted(set(expanded) - set(ids))
    if Counter(i.split(":")[0] for i in missing) != {"merit": 7852, "fashioniq": 4586}:
        raise ValueError("Unexpected number of new gallery images")
    base = {r["image_id"]: ["base", r["image_path"].removeprefix("../")]
            for r in read(ROOT / "data" / TRAIN / "corpus_train.json")}
    for part in queries:
        for q in part:
            if q["query_id"] in old:
                original = old[q["query_id"]]
                for i, path in zip(original["reference_ids"], original["reference_paths"], strict=True):
                    base.setdefault(i, ["base", path])
    with ZipFile(PACK) as archive:
        files = json.loads(archive.read("manifest.json"))["files"]
    files.update(base)
    used = set().union(*pools.values(), (i for part in queries for q in part for i in q["reference_ids"]))
    if used & held or used - files.keys() or any(len(pool) != len(set(pool)) for pool in pools.values()):
        raise ValueError("Missing, repeated or held-out photos")
    Guard.assert_no_eval_overlap("S1 top 50", used)
    Guard.assert_no_eval_overlap("S1 top 50", {i.split(":", 1)[-1] for i in used})
    return dict(parts=queries, pools=pools, cache_ids=ids, new_ids=missing, files={i: files[i] for i in sorted(used)},
                matrix_sha256=sha(matrix), pack_sha256=sha(PACK), selection=dict(cutoff=cutoff, minimum=minimum))


def build() -> None:
    data = prepare()
    dataset = OUT / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    pack = dataset / "s1_top50.bin"
    with ZipFile(pack, "w") as archive:
        archive.writestr(ZipInfo("roster.json"), canonical(data), compress_type=ZIP_DEFLATED)
    write_json(dataset / "dataset-metadata.json", dict(id=f"{OWNER}/{DATASET}", title="CS419 S1 Top50 Roster",
               licenses=[{"name": "other"}], description="Private academic train queries, image IDs and prior teacher scores. Original terms apply."))
    build_notebooks(pack, sha(pack))


def build_notebooks(pack: Path, expected_sha256: str, *, resume_merit: Path | None = None) -> None:
    """Rebuild the notebooks from a verified roster without regenerating its inputs."""
    Guard.assert_trainable("S1 train roster", pack)
    if sha(pack) != expected_sha256:
        raise ValueError("Roster checksum mismatch")
    with ZipFile(pack) as archive:
        data = json.loads(archive.read("roster.json"))
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8")
               for name in (*MODULES, "external_cir.py", "external_mining.py", "lora_data.py", "s1_top50.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    slugs = SLUGS if resume_merit is None else (SLUGS[0] + "-resume",)
    for part, slug in enumerate(slugs):
        folder = OUT / slug
        cfg = dict(slug=slug, part=part, count=len(data["parts"][part]), depth=50, train=TRAIN, roster_sha256=expected_sha256,
                   throughput=throughput_settings(), git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                   source_snapshot=digest([modules, ENTRY]), time_limit_seconds=31500)
        title = "CS419 S1 Top50 " + ("Mixed" if part else "MERIT")
        sources = [*INPUT_SLUGS.values()] + ([SLUGS[0]] if part else [])
        datasets = INPUTS
        if resume_merit is not None:
            from s1_top50 import resume_pools

            Guard.assert_trainable("MERIT previous outputs", resume_merit)
            cfg["resume_sha256"] = sha(resume_merit / "run.json")
            pools = resume_pools(resume_merit, data["parts"][part], cfg)
            missing = [sum(i not in q["known"] for i in q["s1_ids"]) for q in pools]
            print(f"Resuming {sum(bool(n) for n in missing)} queries, {sum(missing)} missing pairs")
            title += " Resume"
            sources.append(SLUGS[0])
            datasets = tuple(name for name in INPUTS if name != "cs419-s1-train-30290")
        notebook = assemble_notebook(cfg, modules, f"# {title}\nOffline train pairs only. No training or submission.", ENTRY)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
        write_json(folder / f"{slug}.ipynb", notebook)
        write_json(folder / "kernel-metadata.json", dict(id=f"{OWNER}/{slug}", title=title, code_file=f"{slug}.ipynb",
                   language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
                   enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE, competition_sources=[COMPETITION],
                   dataset_sources=[f"{OWNER}/{name}" for name in datasets], kernel_sources=[f"{OWNER}/{name}" for name in sources]))
        print(slug, Counter(q["source"] for q in data["parts"][part]), cfg, sha(folder / f"{slug}.ipynb"))


if __name__ == "__main__":
    build()
