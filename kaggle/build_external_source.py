"""Lock the external shortlist, validate Direct provenance, and package private shards."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import sys
from zipfile import ZipFile

from build_external_judge import ACCOUNTS, OWNERS, OUT, ROOT, WAVE, DATA, MODULES, SHARED, QWEN, write_bundle
from build_cir_few_shot_checklist_retry import read_bundle
from cir_labels_core import digest, file_hash, read_json, rows, write_json
from cir_candidate_runtime import train_assets
from external_source_conditions import FLAGS, preprocess
from src.data.schemas import DatasetSplitGuard

DEST = OUT / "source32-v1"
COUNTS = [(78,51,96,1904), (77,72,111,2200), (91,58,111,2199), (71,82,112,2243),
          (72,82,111,2248), (115,93,152,3048), (116,92,152,3045)]
BUDGET = [228,260,260,265,265,345,345]
SOURCES = ["FashionIQ","M-FashionIQ","MERIT"]
ENTRY = """import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from external_source_runtime import run
run(CONFIG)
"""


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def inputs() -> tuple[dict, dict, dict, dict]:
    original = read_json(OUT/"dataset/external_cir.json")
    plan = read_json(WAVE/"plan.json")
    mine = OUT/"mine-v1/external-s1-review.zip"
    require(file_hash(mine)==plan["common"]["mining_sha256"] and
            digest(original)==read_json(OUT/"mine.json")["data_sha256"], "Mining provenance")
    with ZipFile(mine) as z:
        for name, h in json.loads(z.read("manifest.json"))["files"].items():
            require(sha256(z.read(name)).hexdigest()==h, name)
        pairs = [json.loads(line) for line in z.read("judge_pairs.jsonl").splitlines()]
        slots = {(x["query_id"], x["image_id"]): x["selection_branch"]
                 for x in map(json.loads,z.read("candidates.jsonl").splitlines())}
    annotations = {}
    for name in ("fashion_bge","merit","merit_shoes"):
        DatasetSplitGuard.assert_trainable(name, DATA/name)
        for path in (DATA/name).glob("*_queries.json"):
            for row in read_json(path):
                require(row["query_id"] not in annotations, "Duplicate annotation")
                annotations[row["query_id"]] = row
    queries = {}
    for q in original["queries"]:
        key = q["query_id"]
        a = annotations[key]
        require(a["source"]==q["source"] and a["original_split"]==q["original_split"], key)
        if q["source"]=="MERIT":
            split = "val" if q["source_manifest"]=="merit_shoes" and q["split"]=="val" else q["original_split"]
            records = read_json_cached(DATA/q["source_manifest"]/f"{split}_images.json")
            refs = ["merit:"+records[i].get("canonical_id",i) for i in a["reference_ids"]]
            require(refs==q["reference_ids"] and a["caption"]==q["modification_text"], key)
        if q["source"]!="FashionIQ":
            require(a["caption"]==q["modification_text"], key)
        queries[key] = preprocess({**q, "modification_text":a["caption"]})
    require(len(queries)==len(annotations)==1995 and sum(len(q["positive_ids"])>1 for q in original["queries"])==46,"Queries")
    require(sum(c["mapped"] for q in queries.values() for c in q["conditions"])==1694 and
            not any(q["review_reasons"] for q in queries.values() if q["source"]=="MERIT"),"Mapping")
    gt = {(q["query_id"],i) for q in original["queries"] for i in q["positive_ids"]}
    hn = {(q["query_id"],i) for q in original["queries"] for i in q["hard_negative_ids"]}
    require(len(slots)==15960 and len(gt)==2090 and not gt & hn and
            {(p["base_query_id"],p["candidate_id"]) for p in pairs}==slots.keys()|gt, "6+2 + GT")
    require(Counter(slots.values())=={"reranker":11970,"s1_top10":3990},"Branches")
    original_pairs = {p["pair_id"]:p for p in pairs}
    groups = defaultdict(list)
    hashes = {}
    reasons = Counter()
    changed = set()
    runs = {}
    for shard in plan["shards"]:
        folder = WAVE/shard["id"]
        meta = read_json(folder/"kernel-metadata.json")
        bundle = read_bundle(folder/meta["code_file"],shard["sha256"])
        cfg = bundle["config"]
        report = read_json(folder/"output/review_manifest.json")
        path = folder/"output/judgments.jsonl"
        require(meta["model_sources"]==[QWEN] and cfg["qwen"]==QWEN and report["run_id"]==digest(cfg)==shard["run_id"]
                and file_hash(path)==report["sha256"] and all(cfg[k]==v for k,v in plan["common"].items())
                and report["audit"]["components"][0]["parameters"]==33357390064 and not report["fallback_mode"],"Direct lock")
        runs[shard["id"]] = report["run_id"]
        for p,r in zip(cfg["pairs"],rows(path),strict=True):
            key,i,pid = p["base_query_id"],p["candidate_id"],p["pair_id"]
            q = queries[key]
            require(pid==digest([key,i]) and original_pairs.pop(pid)==p and all(r[k]==v for k,v in p.items())
                    and p["reference_ids"]==q["reference_ids"] and p["split"]==q["split"],pid)
            for iid in [*p["reference_ids"],i]:
                h = cfg["hashes"][iid]
                require(hashes.setdefault(iid,h)==h,iid)
            reason = "eligible"
            if r["modification"]!=q["modification"]:
                reason = "caption_changed"
                changed.add(key)
            elif (r["error"] or not r["response_valid"] or r["finish_reason"]!="stop" or r["probability_fallback"]
                  or r["visual_label"] not in ("positive","negative")):
                reason = "invalid_response"
            reasons[reason]+=1
            label = "positive" if (key,i) in gt else "hard_negative" if (key,i) in hn else None
            groups[key].append(dict(query_id=key,pair_id=pid,candidate_id=i,dataset_label=label,
                                    direct_label=r["visual_label"] if reason=="eligible" else None,
                                    direct_reason=reason,direct_run_id=report["run_id"],
                                    direct_caption_hash=digest(r["modification"]),**FLAGS))
    print("Direct",reasons,"changed",len(changed),"review",Counter(e for q in queries.values() for e in q["review_reasons"]),flush=True)
    require(len(pairs)==16887 and not original_pairs and len(groups)==1995 and len(changed)==66
            and reasons=={"eligible":15686,"caption_changed":567,"invalid_response":634}, "Direct audit")
    require(Counter(p["dataset_label"] for g in groups.values() for p in g)==
            {"positive":2090,"hard_negative":450,None:14347},"Official labels")
    return queries, groups, hashes, dict(direct_runs=runs,mining_sha256=file_hash(mine))


read_json_cached = lru_cache(maxsize=8)(read_json)


def partition(queries: dict, groups: dict) -> list[list[str]]:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    strata = defaultdict(list)
    for key,q in queries.items():
        strata[SOURCES.index(q["source"]),len(groups[key]),len(q["reference_ids"])].append(key)
    # Integer allocation by stratum, minimizing absolute deviations from proportional representation.
    types = sorted(strata)
    n = len(types)*7
    constraints = []
    vector = np.eye(n,2*n).reshape(len(types),7,2*n)
    for j,t in enumerate(types):
        amount = len(strata[t])
        constraints.append(LinearConstraint(vector[j].sum(axis=0),amount,amount))
        for i in range(7):
            target = amount*COUNTS[i][t[0]]/sum(c[t[0]] for c in COUNTS)
            for sign in (-1,1):
                v = sign*vector[j,i]
                v[n+j*7+i] = -1
                constraints.append(LinearConstraint(v,-np.inf,sign*target))
    for i,counts in enumerate(COUNTS):
        for d,count in enumerate(counts):
            v = sum(vector[j,i]*(t[1] if d==3 else int(t[0]==d)) for j,t in enumerate(types))
            constraints.append(LinearConstraint(v,count,count))
    result = milp(np.r_[np.zeros(n),np.ones(n)],integrality=np.r_[np.ones(n),np.zeros(n)],
                  bounds=Bounds(0,np.inf),constraints=constraints)
    require(result.success,result.message)
    allocation = result.x[:n].round().astype(int).reshape(-1,7)
    shards = [[] for _ in OWNERS]
    for j,t in enumerate(types):
        taken = Counter()
        ordered = sorted(strata[t],key=lambda k:(-len(queries[k]["conditions"]),-len(queries[k]["modification"]),k))
        for key in ordered:
            i = min((i for i,m in enumerate(allocation[j]) if taken[i]<m),
                    key=lambda i:(taken[i]+0.5)/allocation[j,i])
            taken[i]+=1
            shards[i].append(key)
    require(Counter(k for s in shards for k in s)==Counter(queries.keys()),"Shard overlap")
    for keys,counts in zip(shards,COUNTS,strict=True):
        require(tuple(sum(queries[k]["source"]==d for k in keys) for d in SOURCES)
                +(sum(len(groups[k]) for k in keys),)==counts,"Allocation")
    return shards


def stage() -> None:
    from PIL import Image, ImageOps
    queries,groups,hashes,provenance = inputs()
    shards = partition(queries,groups)
    print("Shards",list(map(len,shards)),flush=True)
    data = read_json(OUT/"dataset/external_cir.json")["images"]
    cirr = ROOT/"data/CIRR"
    DatasetSplitGuard.assert_trainable("CIRR",cirr)
    paths = read_json(cirr/"image_splits/split.rc2.train.json")
    DatasetSplitGuard.assert_no_eval_overlap("CIRR",paths)
    DatasetSplitGuard.assert_no_eval_overlap("external review",hashes.keys())
    files = train_assets(cirr,{i:paths[i] for i in hashes.keys()-data.keys()})
    for i in hashes.keys() & data.keys():
        path = (DATA/data[i][0]).resolve()
        require(path.is_relative_to(DATA.resolve()) and data[i][1]==hashes[i],i)
        files[i] = path

    def inspect(i: str) -> tuple[str,dict]:
        require(file_hash(files[i])==hashes[i],i)
        with Image.open(files[i]) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixels = sha256(f"{rgb.size}:".encode()+rgb.tobytes()).hexdigest()
            return i, dict(sha256=hashes[i],pixels=pixels,size=rgb.size)

    with ThreadPoolExecutor(6) as pool:
        images = dict(pool.map(inspect,sorted(files)))
    print("Images verified",len(images),flush=True)
    ids = [{i for k in keys for i in queries[k]["reference_ids"]+[p["candidate_id"] for p in groups[k]]} for keys in shards]
    datasets = {}
    for owner in ACCOUNTS:
        subset = set.union(*(s for s,o in zip(ids,OWNERS) if o==owner))
        assets = {hashes[i]:files[i] for i in sorted(subset)}
        tag = digest(sorted(assets))[:12]
        pack = DEST/owner/"inputs"
        ref = f"{owner}/external-source-images-{tag}"
        write_json(pack/"dataset-metadata.json",dict(title=f"External Source Images {tag}",id=ref,licenses=[dict(name="other")],
                  description="Private academic review of CIRR, MERIT, FashionIQ and M-FashionIQ images."))
        with ZipFile(pack/"review_images.zip","w") as archive:
            for checksum,path in assets.items():
                archive.write(path,checksum+".img")
        with ZipFile(pack/"review_images.zip") as archive:
            require(all(sha256(archive.read(h+".img")).hexdigest()==h for h in assets),ref)
        datasets[owner] = dict(ref=ref,sha256=file_hash(pack/"review_images.zip"))
    write_json(DEST/"inputs.json",dict(queries=queries,groups=groups,images=images,shards=shards,
                                       datasets=datasets,**provenance,**FLAGS))
    print("Staged",datasets,flush=True)


if __name__=="__main__" and sys.argv[1:] == ["stage"]:
    stage()


def build(quotas: dict) -> list[dict]:
    from external_source_runtime import PROMPT, BATCH, jobs
    import subprocess
    inputs = read_json(DEST/"inputs.json")
    modules = {name:(ROOT/"kaggle"/name).read_text(encoding="utf8") for name in
               (*MODULES,"external_source_conditions.py","external_source_audit.py","external_source_runtime.py")}
    modules.update({name:(ROOT/name).read_text(encoding="utf8") for name in SHARED})
    for name,source in modules.items():
        compile(source,name,"exec")
    common = dict(qwen=QWEN,main_batch_size=12,retry_oom=False,backend="transformers",dtype="bfloat16",
                  do_sample=False,num_beams=1,resolutions=[672,672,896],max_new_tokens=[512,768],
                  batch_sizes=BATCH,prompt_hash=digest(PROMPT),schema_version=1,
                  preprocessing_sha256=digest(modules["external_source_conditions.py"]),
                  direct_runs=inputs["direct_runs"],mining_sha256=inputs["mining_sha256"],
                  git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  git_dirty=bool(subprocess.check_output(["git","status","--porcelain"])),**FLAGS)
    plan = []
    seen = set()
    for i,(owner,keys) in enumerate(zip(OWNERS,inputs["shards"],strict=True)):
        slug = f"external-cir-source-32b-{i+1:02}"
        ref = owner+"/"+slug
        folder = DEST/ref
        require(not (folder/"attempt.json").exists(),"Already launched "+ref)
        dataset = inputs["datasets"][owner]
        require(read_json(DEST/owner/"ready.json")==dataset,"Dataset not ready")
        groups = {k:inputs["groups"][k] for k in keys}
        queries = {k:inputs["queries"][k] for k in keys}
        ids = {i for k in keys for i in queries[k]["reference_ids"]+[p["candidate_id"] for p in groups[k]]}
        images = {i:inputs["images"][i] for i in sorted(ids)}
        pairs = [p for g in groups.values() for p in g]
        config = dict(**common,notebook=ref,budget_sec=BUDGET[i]*60,quota_sec=int(3600*quotas[owner]),
                      account_budget_sec=sum(m*60 for m,o in zip(BUDGET,OWNERS) if o==owner),reserve_sec=240,
                      groups=groups,images=images,queries=queries,pair_count=len(pairs),query_count=len(keys))
        require(config["quota_sec"]>=config["account_budget_sec"] and BUDGET[i]<=(360 if owner=="qgiaaa" else 540),"Quota")
        require(len(pairs)==COUNTS[i][-1] and len(keys)==sum(COUNTS[i][:-1]),ref)
        for job in jobs(config,{},"source",pairs):
            require(job["pid"] not in seen and job["ids"][:-1]==queries[job["key"]]["reference_ids"],ref)
            seen.add(job["pid"])
        for p in pairs:
            require(not p["direct_label"] or (p["direct_reason"]=="eligible" and
                    p["direct_caption_hash"]==digest(queries[p["query_id"]]["modification"])),p["pair_id"])
        write_bundle(folder,owner,slug,f"External CIR Source 32B {i+1:02}",config,modules,entry=ENTRY)
        meta = read_json(folder/"kernel-metadata.json")
        meta["dataset_sources"] = [dataset["ref"]]
        write_json(folder/"kernel-metadata.json",meta)
        notebook = folder/meta["code_file"]
        for cell in read_json(notebook)["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),cell["id"],"exec")
        locked = read_bundle(notebook,file_hash(notebook))["config"]
        require(digest(locked)==digest(dict(**config,implementation=digest([modules,ENTRY]))),ref)
        plan.append(dict(id=ref,timeout=config["budget_sec"],dataset=dataset["ref"],sha256=file_hash(notebook),
                         run_id=digest(locked),queries=len(keys),pairs=len(pairs),counts=COUNTS[i],
                         mean_caption=sum(len(q["modification"]) for q in queries.values())/len(keys),
                         mean_conditions=sum(len(q["conditions"]) for q in queries.values())/len(keys),
                         refs=Counter(len(q["reference_ids"]) for q in queries.values())))
        print(ref,len(keys),len(pairs),notebook.stat().st_size,flush=True)
    require(len(seen)==16887,"Pair coverage")
    write_json(DEST/"plan.json",plan)
    return read_json(DEST/"plan.json")
