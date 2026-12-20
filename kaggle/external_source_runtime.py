"""Single-load offline source verification on a private Kaggle RTX PRO 6000."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import gc
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

from cir_candidate_generation import GenerationRequest, TransformersGenerator
from cir_candidate_runtime import audited_model, resize_image
from cir_labels_core import canonical, digest, write_json, write_rows
from cir_labels_runtime import INPUT, cuda_info, find_qwen, validate_weights
from external_source_conditions import FLAGS, validate, validate_retry, verdict
from external_source_audit import evaluate_all, retry_targets, route, zoom

PROMPT = """Blind visual verification. Reference R1, R2 etc are in Product order. Text within Product tags identifies references only, never proof or extra requirements. The last image is the candidate. Use original request and check each listed predicate independently. Do not invent preservation rules. Compare only to the specified reference. Observe image evidence, never infer occluded details or unseen properties. Treat examples as illustrative. Each ID covers its ENTIRE span in context, including qualifiers. P only if all required parts pass. For OR one suffices, F must explicitly rule out every alternative. Respect NOT inside the predicate (P means requested negation holds). F needs a clear visible contradiction, describe what is visible instead. Failure to locate is U. N for NON_VISUAL or not verifiable. CONDITIONAL needs direct proof. Z only for a visible tiny detail that higher resolution could resolve, never for occlusion. U for ambiguity. Return only compact JSON with every listed ID exactly once. Format {"s1":["P","R1: long sleeves","short sleeves"]}. Use P/F/U/N/Z. For comparison or PRESERVE include short reference evidence prefixed R1: etc for the mapped reference, else empty string allowed. Always include concrete candidate evidence or limiting reason. About 3-8 words each. No verdict, metadata or explanations."""
STAGES = ("source","checklist","retry")
RECHECK = ("retry_672", "retry_896")
RECHECK_RULES = """
Return exactly the keys in the template, in order. Do not skip an ID even if uncertain.
Replace each ? with P/F/U/N/Z. Give N for NON_VISUAL, U for unclear evidence.
Keep three strings per ID. Keep an empty reference string when no comparison is requested.
For a comparison use only the specified reference number, never another product.
Replace the evidence placeholders with short observations. No markdown or extra keys.
"""
BATCH = dict(short=12,complex=12,multi=10,merit2=10,merit3=8,checklist=12,retry=6)


def reader(root: Path, images: dict, refs: set[str]):
    from PIL import Image, ImageOps
    archives = list(root.rglob("review_images.zip"))
    if archives:
        path, = archives
        archive = ZipFile(path)
    else:
        archive = None
        first, = root.rglob(next(iter(images.values()))["sha256"]+".img")
        folder = first.parent

    @lru_cache(maxsize=48)
    def decode(i: str):
        h = images[i]["sha256"]
        name = h+".img"
        blob = archive.read(name) if archive else (folder/name).read_bytes()
        if sha256(blob).hexdigest()!=h:
            raise ValueError(i)
        with Image.open(BytesIO(blob)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    # Bound the reference cache by the shard's unique IDs and two allowed sizes.
    @lru_cache(maxsize=2*len(refs))
    def reference(i: str, edge: int):
        if edge==896:
            return resize_image(decode(i).copy(),896)
        return resize_image(reference(i,896).copy(),672)

    @lru_cache(maxsize=96)
    def load(i: str, edge: int):
        return reference(i,edge) if i in refs else resize_image(decode(i).copy(),edge)
    return load


def prompt(q: dict, stage: str, focus: list[str]) -> str:
    items = {s["id"]:[s["source_span"],s["reference_index"],s["operation"],s["logic"],
                      s["requirement_type"],s["visibility"],s["comparison"]] for s in q["conditions"]}
    instruction = "" if stage=="source" else (
        "\nIndependently recheck the evidence closely. Inspect these IDs first, still return every ID: "+",".join(focus))
    return (PROMPT+instruction+"\nOriginal request:\n"+q["modification"]+
            "\n[span, reference number, action, logic, type, visibility, comparison]:\n"+canonical(items))


def request(job: dict, load) -> GenerationRequest:
    content = []
    for index,i in enumerate(job["ids"],1):
        title = "Candidate" if index==len(job["ids"]) else f"Reference R{index}"
        content.extend([dict(type="text",text=title),dict(type="image",image=load(i,job["edge"]))])
    content.append(dict(type="text",text=job["text"]))
    return GenerationRequest(job["pid"],[dict(role="user",content=content)],job["ids"],job["cap"])


def recheck_prompt(q: dict) -> str:
    template = {}
    for s in q["conditions"]:
        reference = f'R{s["reference_index"]}: observation' if s["comparison"] else ""
        template[s["id"]] = ["?", reference, "candidate observation"]
    return prompt(q, "source", []) + RECHECK_RULES + json.dumps(template, ensure_ascii=False)


def check_retry(config: dict, q: dict, text: str, finish: str) -> dict:
    return validate_retry(q, text, finish, normalize_merit=config.get("normalize_merit") is True)


def restore(config: dict, parent_zip: Path | None = None) -> dict:
    """Re-parse the pinned raw outputs, including invalid calls, without resampling Source-ID."""
    records = {}
    owners = {p["pair_id"]: key for key, group in config["groups"].items() for p in group}
    history = config["history"]
    if history == "parent_zip":
        if parent_zip is None:
            parent_zip, = INPUT.rglob("external-source.zip")
        payload = parent_zip.read_bytes()
        if sha256(payload).hexdigest() != config["parent_zip_sha256"]:
            raise ValueError("Parent ZIP mismatch")
        with ZipFile(BytesIO(payload)) as archive:
            fields = ("pair_id", "query_id", "stage", "text", "finish_reason", "edge")
            history = [{k: r[k] for k in fields} for r in map(json.loads, archive.open("checkpoint.jsonl"))]
        if digest(history) != config["history_sha256"]:
            raise ValueError("Parent history mismatch")
    for raw in history:
        pid, stage = raw["pair_id"], raw["stage"]
        if stage not in STAGES or (pid, stage) in records or owners[pid] != raw["query_id"]:
            raise ValueError("Invalid parent checkpoint")
        q = config["queries"][owners[pid]]
        check = validate(q, raw["text"], raw["finish_reason"])
        if not check["valid"]:
            check = check_retry(config, q, raw["text"], raw["finish_reason"])
        label = verdict(q, check["evidence"])["label"] if check["valid"] else None
        records[pid, stage] = dict(**raw, **check, label=label, **FLAGS)
    return records


def jobs(config: dict, records: dict, stage: str, labels: list[dict]) -> list[dict]:
    result = []
    targets = retry_targets(config,labels,records,stage) if stage in RECHECK else {}
    for p in labels:
        pid = p["pair_id"]
        key = p["query_id"]
        q = config["queries"][key]
        src = records.get((pid,"source"))
        if (pid,stage) in records:
            continue
        focus = []
        if stage in RECHECK:
            if pid not in targets:
                continue
            priority = 0 if p["dataset_label"] else 1 if "invalid" in targets[pid] else 2
        elif stage=="source":
            priority = 0 if p["dataset_label"] else 1 if not p["direct_label"] else 2 if p["direct_label"]=="positive" else 3
        else:
            if not src:
                continue
            prior = src if stage=="checklist" else records.get((pid,"checklist"))
            if not prior or (stage=="retry" and not zoom(q,prior)):
                continue
            priority = route(q,p,src) if stage=="checklist" else int(not p["dataset_label"])
            if priority is None:
                continue
            focus = [s["id"] for s in q["conditions"] if s["requirement_type"]=="mandatory"
                     and s["visibility"]!="NON_VISUAL" and (not prior["valid"] or prior["evidence"][s["id"]][0]!="P")]
            if not focus:
                focus = [s["id"] for s in q["conditions"] if s["visibility"]!="NON_VISUAL"]
        count = len(q["conditions"])
        ids = q["reference_ids"]+[p["candidate_id"]]
        bucket = stage
        if stage=="source":
            bucket = {"FashionIQ":"short" if count<=2 else "complex","M-FashionIQ":"multi",
                      "MERIT":f"merit{len(ids)-1}"}[q["source"]]
        if stage in RECHECK:
            bucket = "checklist" if stage=="retry_672" else "retry"
        edge = 896 if stage in ("retry","retry_896") else 672
        cap = 768 if count>=7 or len(q["modification"])>850 else 512
        text = recheck_prompt(q) if stage in RECHECK else prompt(q,stage,focus)
        def area(i: str) -> int:
            w,h = config["images"][i]["size"]
            return int(w*h*min(1,edge/max(w,h))**2)
        result.append(dict(priority=priority,bucket=bucket,cap=cap,key=key,pid=pid,edge=edge,ids=ids,text=text,
                           reasons=targets.get(pid, []),
                           order=(priority,bucket,cap,count,len(text)//96,len(ids),sum(map(area,ids))//150000,key)))
    return sorted(result,key=lambda j:j["order"])


def infer(generator, batch: list, stats: dict, deadline: float):
    torch = generator.runtime[0]
    if time.monotonic()>=deadline:
        return
    try:
        # Disable the backend's internal split so every retry is observable.
        result = list(generator._batch(batch))
    except torch.OutOfMemoryError:
        stats["oom"]+=1
    else:
        yield from result
        return
    gc.collect()
    torch.cuda.empty_cache()
    if len(batch)>1:
        mid = len(batch)//2
        yield from infer(generator,batch[:mid],stats,deadline)
        yield from infer(generator,batch[mid:],stats,deadline)
    else:
        stats["failed_oom"].append(batch[0].key)


def execute(config: dict, generator, load, stage: str, pending: list, records: dict, stats: dict,
            start: float, work: Path) -> None:
    torch = generator.runtime[0]
    t0 = time.monotonic()
    sizes = BATCH.copy()
    stop = start+config["budget_sec"]-config["reserve_sec"]
    if stage=="checklist":
        stop -= min(360,max(0,stop-t0)*0.12)
    n = 0
    total = len(pending)
    stats["scheduled"][stage] = total
    next_mark = 100
    remaining = Counter(j["key"] for j in pending)
    done = 0
    cursor = 0
    per_pair = 5.8
    bucket_times = {}
    print(stage,total,"scheduled",flush=True)

    def take() -> list:
        nonlocal cursor
        if cursor>=total:
            return []
        first = pending[cursor]
        end = cursor
        while end<min(cursor+sizes[first["bucket"]],total) and pending[end]["order"][:3]==first["order"][:3]:
            end+=1
        batch = pending[cursor:end]
        cursor = end
        return batch

    def prepare(batch: list) -> list:
        return [request(j,load) for j in batch]

    with ThreadPoolExecutor(1) as pool, (work/"checkpoint.jsonl").open("a",encoding="utf8") as journal:
        batch = take()
        future = pool.submit(prepare,batch)
        while batch:
            bucket = batch[0]["bucket"]
            now = time.monotonic()
            if now+max(40,bucket_times.get(bucket,per_pair*len(batch))*1.15)>stop:
                break
            requests = future.result()
            upcoming = take()
            future = pool.submit(prepare,upcoming)
            oom_before = stats["oom"]
            torch.cuda.reset_peak_memory_stats()
            by_id = {j["pid"]:j for j in batch}
            for pid,output in infer(generator,requests,stats,stop):
                job = by_id[pid]
                q = config["queries"][job["key"]]
                check = (check_retry(config, q, output.text, output.finish_reason) if stage in RECHECK
                         else validate(q, output.text, output.finish_reason))
                label = verdict(q,check["evidence"])["label"] if check["valid"] else None
                record = dict(pair_id=pid,query_id=job["key"],stage=stage,edge=job["edge"],bucket=bucket,
                              max_tokens=job["cap"],prompt_sha256=digest(job["text"]),label=label,
                              retry_reasons=job["reasons"],
                              seconds=output.elapsed_seconds/output.batch_size,**asdict(output),**check,**FLAGS)
                records[pid,stage] = record
                journal.write(canonical(record)+"\n")
                remaining[job["key"]]-=1
                done += int(remaining[job["key"]]==0)
                n+=1
            journal.flush()
            allocated = torch.cuda.max_memory_allocated()/2**30
            reserved = torch.cuda.max_memory_reserved()/2**30
            stats["peak_allocated_gib"] = max(stats["peak_allocated_gib"],allocated)
            stats["peak_reserved_gib"] = max(stats["peak_reserved_gib"],reserved)
            now = time.monotonic()
            per_pair = (now-t0)/max(n,1)
            bucket_times[bucket] = max((records[j["pid"],stage]["elapsed_seconds"] for j in batch
                                        if (j["pid"],stage) in records),default=60)
            eta = per_pair*(total-n)
            if stats["oom"]>oom_before or reserved>87:
                sizes[bucket] = max(1,sizes[bucket]//2 if stats["oom"]>oom_before else sizes[bucket]-1)
                torch.cuda.empty_cache()
            elif reserved<82 and (eta>stop-now or per_pair>6.2) and len(batch)==sizes[bucket]:
                sizes[bucket] = min(BATCH[bucket]+2,sizes[bucket]+1)
            if n>=next_mark or not upcoming or n==len(batch):
                try:
                    usage = torch.cuda.utilization()
                except Exception:
                    usage = None
                results = [r for r in records.values() if r["stage"]==stage]
                event = dict(stage=stage,queries=done,pairs=n,total=total,seconds_per_pair=per_pair,
                             pairs_per_second=1/per_pair if per_pair > 0 else None,
                             eta_sec=eta,reserved_gib=reserved,allocated_gib=allocated,
                             gpu_utilization=usage,bucket=bucket,batch=len(batch),next_size=sizes[bucket],
                             budget_remaining_sec=start+config["budget_sec"]-now,
                             account_unreserved_sec=(config["quota_sec"]-config["account_budget_sec"]
                                                     if config.get("quota_sec") is not None else None),
                             valid=sum(r["valid"] for r in results),truncated=sum(r["finish_reason"]=="length" for r in results),
                             policy="normal" if per_pair<=5.8 else "limit_checks" if per_pair<=6.2 else
                                    "adapt" if per_pair<=7 else "coverage")
                stats["events"].append(event)
                print(canonical(event),flush=True)
                next_mark = (n//100+1)*100
            batch = upcoming
    stats["times"][stage] = time.monotonic()-t0


def export(config: dict, records: dict, stats: dict, work: Path, start: float) -> Path:
    t0 = time.monotonic()
    labels, rel = evaluate_all(config,records)
    stats["times"]["audit"] = time.monotonic()-t0
    t0 = time.monotonic()
    pairs = [p for g in config["groups"].values() for p in g]
    data = dict(query_conditions=list(config["queries"].values()),direct_cache_audit=pairs,
                final_labels=labels,query_reliability=rel,anchor_conflicts=[r for r in rel if r["anchor_conflict"]],
                manual_review=[p for p in labels if p["manual_review"]],
                unjudged=[p for p in labels if p["source_id_label"] is None],
                source_id_judgments=[r for r in records.values() if r["stage"]=="source"],
                checklist_judgments=[r for r in records.values() if r["stage"]!="source"],
                checkpoint=list(records.values()))
    for name,values in data.items():
        write_rows(work/(name+".jsonl"),values)
    stats["counts"] = {}
    for stage in RECHECK if "history" in config else STAGES:
        rs = [r for r in records.values() if r["stage"]==stage]
        stats["counts"][stage] = dict(attempts=len(rs),valid=sum(r["valid"] for r in rs),
                truncated=sum(r["finish_reason"]=="length" for r in rs),
                input_tokens=sum(r["prompt_tokens"] for r in rs),output_tokens=sum(r["generated_tokens"] for r in rs),
                batch_sizes=Counter(r["batch_size"] for r in rs))
    manifest = dict(run_id=digest(config),notebook=config["notebook"],queries=len(rel),pairs=len(labels),
                    valid_source=len(labels)-len(data["unjudged"]),**FLAGS)
    write_json(work/"manifest.json",manifest)
    write_json(work/"shard_manifest.json",dict(**manifest,groups=config["groups"],images=config["images"]))
    write_json(work/"runtime_config.json",{k:v for k,v in config.items() if k not in ("queries","groups","images","history")})
    stats["times"]["export_rows"] = time.monotonic()-t0
    stats["wall_sec"] = time.monotonic()-start
    write_json(work/"runtime_statistics.json",stats)
    files = sorted(work.glob("*.json*"))
    checksums = work/"checksums.sha256"
    checksums.write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files),encoding="utf8")
    output = work.parent/("external-retry.zip" if "history" in config else "external-source.zip")
    with ZipFile(output,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for path in [*files,checksums]:
            z.write(path,path.name)
    print(canonical(manifest),sha256(output.read_bytes()).hexdigest(),flush=True)
    return output


def run(config: dict) -> None:
    import transformers
    start = time.monotonic()
    work = Path("/kaggle/working/source32")
    work.mkdir(parents=True,exist_ok=True)
    supplemental = "history" in config
    expected_prompt = digest(PROMPT + RECHECK_RULES if supplemental else PROMPT)
    if any(config.get(k) is not v for k,v in FLAGS.items()) or config["prompt_hash"]!=expected_prompt:
        raise ValueError("Invalid lock")
    if len(config["queries"])!=config["query_count"] or sum(map(len,config["groups"].values()))!=config["pair_count"]:
        raise ValueError("Invalid shard")
    refs = {i for q in config["queries"].values() for i in q["reference_ids"]}
    load = reader(INPUT,config["images"],refs)
    gpu = cuda_info()
    snapshot = find_qwen("32b")
    validate_weights(snapshot,"qwen3_vl")
    records = restore(config) if supplemental else {}
    for r in config.get("resume",[]):
        if r["valid"]:
            records[r["pair_id"],r["stage"]] = r
    before = time.monotonic()
    generator = TransformersGenerator(snapshot,config)
    audit = generator.inspect_model(lambda m:audited_model(config["qwen"],m,"offline_candidate_judge"))
    if audit["components"][0]["parameters"]!=33357390064:
        raise ValueError("Unexpected model")
    stats = dict(gpu=gpu,audit=audit,transformers=transformers.__version__,scheduled={},events=[],
                 times=dict(preflight=before-start,load=time.monotonic()-before),oom=0,failed_oom=[],
                 peak_allocated_gib=0,peak_reserved_gib=0,**FLAGS)
    print("Model loaded",stats["times"],flush=True)
    labels = [p for g in config["groups"].values() for p in g]
    for stage in RECHECK if supplemental else STAGES:
        t0 = time.monotonic()
        if stage!="source":
            labels,rel = evaluate_all(config,records,blind=stage=="checklist")
            if stage=="checklist":
                write_rows(work/"initial_reliability.jsonl",rel)
        pending = jobs(config,records,stage,labels)
        if stage=="checklist":
            source_count = sum(r["stage"]=="source" for r in records.values())
            rate = stats["times"]["source"]/max(source_count,1)
            limit = 5 if rate<=5.8 else 4 if rate<=6.2 else 3 if rate<=7 else 2
            stats["checklist_requested"] = len(pending)
            pending = [j for j in pending if j["priority"]<=limit]
        stats["times"][stage+"_prepare"] = time.monotonic()-t0
        execute(config,generator,load,stage,pending,records,stats,start,work)
        if supplemental:
            stats.setdefault("unprocessed", {})[stage] = [j["pid"] for j in pending if (j["pid"],stage) not in records]
    export(config,records,stats,work,start)
