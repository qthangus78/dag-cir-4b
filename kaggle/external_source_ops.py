"""Local Windows coordination for the seven private Kaggle notebooks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import re
import sys
import time

from build_external_source import ACCOUNTS, DEST, OUT, QWEN, require
from cir_labels_core import file_hash, read_json, write_json

# Use the existing local DPAPI profiles. Credentials never enter the notebook builder.
sys.path.append(str(OUT/"one-off-scripts"))
from watch_external_judge import cli, profile, ready, status


def quota(env: dict) -> float:
    answer = cli(env,"quota","--format","json")
    data = json.loads(answer[answer.index("[\n"):])
    return float(next(r["remaining"] for r in data if r["resource"]=="GPU").rstrip("h"))


def prepare(owner: str) -> None:
    env = profile(owner)
    item = read_json(DEST/"inputs.json")["datasets"][owner]
    ref = item["ref"]
    folder = DEST/owner/"inputs"
    require(ref.startswith(owner+"/external-source-images-") and read_json(folder/"dataset-metadata.json")["id"]==ref
            and file_hash(folder/"review_images.zip")==item["sha256"]
            and {p.name for p in folder.iterdir()}=={"dataset-metadata.json","review_images.zip"},ref)
    print(owner,quota(env),"h",ref,flush=True)
    if not ready(env,ref):
        answer = cli(env,"datasets","create","-p",".","--keep-tabular","--quiet",cwd=folder,timeout=1800)
        print(owner,"private upload", "private Dataset is being created" in answer,flush=True)
    for _ in range(36):
        if ready(env,ref):
            print(ref,"ready",flush=True)
            write_json(DEST/owner/"ready.json",item)
            return
        time.sleep(15)
    raise TimeoutError(ref)


def parallel(action, items: list | tuple) -> list:
    with ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(action,items))


if __name__=="__main__" and sys.argv[1:]==["prepare"]:
    parallel(prepare,ACCOUNTS)


def preflight(owner: str) -> tuple[dict,float]:
    env = profile(owner)
    ref = read_json(DEST/owner/"ready.json")["ref"]
    require(ready(env,ref),ref)
    model = cli(env,"models","variations","versions","files",QWEN,"--page-size","200")
    require(all(f"model-{i:05}-of-00014.safetensors" in model for i in range(1,15))
            and "config.json" in model and "tokenizer.json" in model,owner+" model access")
    hours = quota(env)
    print(owner,ref,"ready, model accessible, quota",hours,flush=True)
    return env,hours


def launch(item: tuple[dict,dict]) -> None:
    env,shard = item
    ref = shard["id"]
    folder = DEST/ref
    meta = read_json(folder/"kernel-metadata.json")
    require(meta["id"]==ref and meta["is_private"] is True and meta["enable_internet"] is False
            and meta["model_sources"]==[QWEN] and meta["dataset_sources"]==[shard["dataset"]]
            and meta["machine_shape"]=="NvidiaRtxPro6000" and meta["enable_gpu"] is True
            and file_hash(folder/meta["code_file"])==shard["sha256"],ref)
    attempt = folder/"attempt.json"
    with attempt.open("x",encoding="utf8") as stream:
        json.dump(dict(at=time.time(),**shard),stream)
    answer = cli(env,"kernels","push","-p",str(folder),"--accelerator","NvidiaRtxPro6000",
                 "--timeout",str(shard["timeout"]),timeout=300)
    match = re.search(r"Kernel version (\d+) successfully pushed",answer)
    if not match:
        print(ref,"Unconfirmed",answer[:600],flush=True)
        return
    receipt = dict(at=datetime.now().astimezone().isoformat(),version=int(match[1]),**shard)
    write_json(folder/"receipt.json",receipt)
    print(ref,receipt["version"],receipt["at"],flush=True)


def state(item: tuple[dict,dict], logs: bool = False) -> str:
    env,shard = item
    folder = DEST/shard["id"]
    receipt = read_json(folder/"receipt.json")
    ref = f'{shard["id"]}/{receipt["version"]}'
    result = status(env,ref)
    if logs and result in {"RUNNING","ERROR","COMPLETE"}:
        answer = cli(env,"kernels","logs",ref,timeout=90)
        (folder/"initial.log").write_text(answer,encoding="utf8")
        print(ref,answer[-600:],flush=True)
    return result


def main(mode: str) -> None:
    from build_external_source import build
    if mode in ("push","build"):
        checks = dict(zip(ACCOUNTS,parallel(preflight,ACCOUNTS)))
        envs = {o:e for o,(e,h) in checks.items()}
        hours = {o:h for o,(e,h) in checks.items()}
        write_json(DEST/"quota_before.json",dict(at=time.time(),hours=hours))
        plan = build(hours)
    else:
        envs = dict(zip(ACCOUNTS,parallel(profile,ACCOUNTS)))
        plan = read_json(DEST/"plan.json")
    items = [(envs[s["id"].split("/")[0]],s) for s in plan]
    if mode=="push":
        parallel(launch,items)
    if mode in ("status","logs","push"):
        parallel(lambda x:state(x,mode=="logs"),[x for x in items if (DEST/x[1]["id"]/"receipt.json").exists()])
    if mode=="collect":
        from collect_external_source import collect
        collect(items,envs)


if __name__=="__main__" and sys.argv[1:]!=["prepare"]:
    main(sys.argv[1])
