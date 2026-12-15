"""Verify the v1 review and stage seven private Qwen32B notebooks by query."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import subprocess
from zipfile import ZipFile

from build_external_cir import DATA, OUT, ROOT
from build_cir_candidate_judge import MODULES, QWEN, SHARED, write_bundle
from cir_candidate_runtime import train_assets
from cir_labels_core import digest, file_hash, read_json, rows, write_json
from collect_external_cir import verify_review
from external_judge import FLAGS
from src.data.schemas import DatasetSplitGuard

WAVE = OUT / "judge32-v1"
ACCOUNTS = ("thngtrnnhquc", "ducphuc16", "thienkimtranvan", "qgiaaa")
OWNERS = [ACCOUNTS[0], *(owner for owner in ACCOUNTS[1:] for _ in range(2))]
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from external_judge import run
run(CONFIG)
"""


def partition(pairs: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["base_query_id"]].append(pair)
    if len(groups) != 1995 or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("Unexpected query count or duplicate pair")
    shards = [[] for _ in OWNERS]
    costs = [0] * len(shards)
    counts = [0] * len(shards)
    ordered = sorted(groups.values(), key=lambda g: (-len(g[0]["reference_ids"]), -len(g), g[0]["base_query_id"]))
    for group in ordered:
        i = min((i for i in range(len(shards)) if counts[i] < 285), key=costs.__getitem__)
        shards[i].extend(group)
        counts[i] += 1
        costs[i] += len(group) * (1 + len(group[0]["reference_ids"]))
    return shards


def stage(folder: Path, pairs: list[dict], data: dict, mining_hash: str) -> dict:
    shards = partition(pairs)
    ids = [{i for p in shard for i in [*p["reference_ids"], p["candidate_id"]]} for shard in shards]
    used = set.union(*ids)
    cirr = ROOT / "data/CIRR"
    DatasetSplitGuard.assert_trainable("CIRR", cirr)
    paths = read_json(cirr / "image_splits/split.rc2.train.json")
    DatasetSplitGuard.assert_no_eval_overlap("CIRR train", paths)
    files = train_assets(cirr, {i: paths[i] for i in used - data["images"].keys()})
    for iid in used & data["images"].keys():
        relative, checksum = data["images"][iid]
        path = (DATA / relative).resolve()
        if not path.is_relative_to(DATA.resolve()) or file_hash(path) != checksum:
            raise ValueError(f"Image changed: {iid}")
        files[iid] = path
    hashes = {i: file_hash(p) for i, p in files.items()}
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf8")
               for name in (*MODULES, "external_judge_input.py", "external_judge.py")}
    modules.update({name: (ROOT / name).read_text(encoding="utf8") for name in SHARED})
    for name, source in modules.items():
        compile(source, name, "exec")
    common = dict(qwen=QWEN, main_batch_size=8, retry_oom=True, mining_sha256=mining_hash,
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)), **FLAGS)
    plan = {"common": common, "shards": [], "datasets": {}, "pair_count": len(pairs)}
    for owner in ACCOUNTS:
        subset = set.union(*(s for s, o in zip(ids, OWNERS) if o == owner))
        assets = {hashes[i]: files[i] for i in sorted(subset)}
        pack = folder / owner / "inputs"
        tag = digest(sorted(assets))[:12]
        ref = f"{owner}/external-cir-images-{tag}"
        write_json(pack / "dataset-metadata.json", {
            "title": f"External CIR Images {tag}", "id": ref, "licenses": [{"name": "other"}],
            "description": "Private offline academic review. CIRR, FashionIQ, M-FashionIQ and MERIT.",
        })
        with ZipFile(pack / "review_images.zip", "w") as z:
            for checksum, image in assets.items():
                z.write(image, checksum + ".img")
        plan["datasets"][owner] = ref
    for n, (owner, shard, images) in enumerate(zip(OWNERS, shards, ids, strict=True), 1):
        slug = f"external-cir-judge-32b-{n:02}"
        config = dict(**common, pairs=shard, hashes={i: hashes[i] for i in sorted(images)})
        dest = folder / owner / slug
        write_bundle(dest, owner, slug, f"External CIR Judge 32B {n:02}", config, modules, entry=ENTRY)
        meta = read_json(dest / "kernel-metadata.json")
        meta["dataset_sources"] = [plan["datasets"][owner]]
        write_json(dest / "kernel-metadata.json", meta)
        notebook = dest / meta["code_file"]
        for cell in read_json(notebook)["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
        plan["shards"].append(dict(id=meta["id"], count=len(shard), query_count=285,
                                   run_id=digest(dict(**config, implementation=digest([modules, ENTRY]))),
                                   pairs=[p["pair_id"] for p in shard], sha256=file_hash(notebook)))
    write_json(folder / "plan.json", plan)
    return plan


def build() -> dict:
    mine = OUT / "mine-v1"
    data = read_json(OUT / "dataset/external_cir.json")
    verify_review(mine, read_json(OUT / "mine.json"), data)
    pairs = rows(mine / "judge_train.jsonl") + rows(mine / "judge_val.jsonl")
    return stage(WAVE, pairs, data, read_json(mine / "verified.json")["zip_sha256"])
