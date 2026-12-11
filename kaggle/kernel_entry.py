"""Kaggle kernel entry point: install pinned deps, locate inputs, run scripts/kaggle_run.py.

Built into outputs/kaggle_bundle/kernel/ by scripts/kaggle_package.py, which embeds the
job (which config / split / shard to run) in EMBEDDED_JOB: a script kernel uploads only
its code file, so a job.json next to it never reaches Kaggle. Results land in /kaggle/working/out
and are kept as the kernel's output. No proprietary API is used (CR-02): models come
from the public Hugging Face hub.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

# Same versions as the laptop runs logged in docs/experiments (torch comes from the
# Kaggle image and is recorded in kaggle_env.json).
PINNED = [
    "transformers==5.24.1",
    "accelerate==1.16.0",
    "qwen-vl-utils==0.0.14",
    "faiss-cpu==1.16.0",
    "safetensors==0.8.0",
]
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DEPS_MANIFEST = "cs419_offline_deps.json"  # written by kaggle/offline_deps.py
EMBEDDED_JOB: dict | None = None  # filled in by scripts/kaggle_package.py (Kaggle uploads only this file)


def _find(marker: str) -> Path:
    """First directory under /kaggle/input that contains `marker` (mount paths vary)."""
    for hit in sorted(INPUT.glob(f"**/{marker}")):
        return hit.parent
    raise SystemExit(f"'{marker}' not found under {INPUT}; attach the dataset to the kernel.")


def _code_dir() -> Path:
    src = WORK / "code"
    if (src / "scripts" / "run_retrieval.py").exists():
        return src
    try:
        root = _find("scripts/run_retrieval.py").parent
        shutil.copytree(root, src, dirs_exist_ok=True)
    except SystemExit:
        # Uploaded with --dir-mode zip and not unpacked by Kaggle.
        root = _find("scripts.zip")
        src.mkdir(parents=True, exist_ok=True)
        for z in root.glob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(src / z.stem)
        for f in root.iterdir():
            if f.is_file() and f.suffix != ".zip":
                shutil.copy2(f, src / f.name)
    return src


def _install(job: dict) -> None:
    """Install PINNED from PyPI, or (internet-off kernels) from the attached deps output.

    Offline, the Hugging Face cache of the deps kernel is used read-only and the hub is
    never contacted; the model revisions are the ones in the deps manifest.
    """
    if not job.get("offline"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINNED], check=True)
        return
    deps = _find(DEPS_MANIFEST)
    manifest = json.loads((deps / DEPS_MANIFEST).read_text(encoding="utf-8"))
    if sorted(manifest["pinned"]) != sorted(PINNED):
        raise SystemExit(f"[kernel] offline deps were built for {manifest['pinned']}, this kernel pins {PINNED}: "
                         "rebuild them with `kaggle_package.py --job deps`.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links",
                    str(deps / "wheels"), *PINNED], check=True)
    os.environ.update({"HF_HUB_CACHE": str(deps / "hf_hub"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       # recorded in the verifier cache meta (model_revisions): which weights scored it
                       "CS419_MODEL_REVISIONS": json.dumps(manifest["models"])})
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    shutil.copy2(deps / DEPS_MANIFEST, WORK / "out" / DEPS_MANIFEST)
    print(f"[kernel] offline: wheels + models from {deps} (models: {manifest['models']})", flush=True)


def _log_gpu() -> None:
    """Record which accelerator the session really got (Kaggle can substitute one)."""
    import torch

    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"[kernel] torch {torch.__version__}, GPUs: {names or 'none'}", flush=True)


def _cirr_root() -> Path:
    """CIRR root in the layout CIRRDataset reads (README "CIRR data layout").

    The mirror keeps the annotations one level down (CIRR/cirr/{captions,image_splits})
    beside the images (CIRR/{dev,test1,train}); a symlink view in /tmp joins them
    without copying images.
    """
    ann = _find("cirr/captions")  # .../CIRR/cirr
    root = ann.parent
    if (root / "captions").is_dir():
        return root
    view = Path("/tmp/cirr_view")
    view.mkdir(parents=True, exist_ok=True)
    links = {"captions": ann / "captions", "image_splits": ann / "image_splits"}
    links.update({d: root / d for d in ("dev", "test1", "train") if (root / d).exists()})
    for name, target in links.items():
        if not (view / name).exists():
            (view / name).symlink_to(target, target_is_directory=True)
    print(f"[kernel] CIRR view {view} -> {sorted(links)} from {root}", flush=True)
    return view


def _gpu_count() -> int:
    import torch

    return torch.cuda.device_count()


def _run_all(cmds: list[list[str]], code: Path, env: dict[str, str], logs: Path) -> None:
    """One process per GPU; stop on the first failure and show its log tail."""
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for gpu, cmd in enumerate(cmds):
        log = logs / f"verifier_gpu{gpu}.log"
        print(f"[kernel] GPU {gpu}: {' '.join(cmd[1:])} > {log}", flush=True)
        procs.append((subprocess.Popen(cmd, cwd=code, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                       stdout=log.open("w", encoding="utf-8"), stderr=subprocess.STDOUT), log))
    failed = [log for proc, log in procs if proc.wait() != 0]
    for _, log in procs:
        print(log.read_text(encoding="utf-8", errors="replace")[-2500:])
    if failed:
        raise SystemExit(f"[kernel] verifier step failed: {failed}")


def verifier_job(job: dict, code: Path) -> None:
    """A0 shortlist (CIRR, if none given) -> score_verifier_cache.py on every GPU -> outputs."""
    env = {**os.environ, "HF_HOME": "/tmp/hf", "PYTHONIOENCODING": "utf-8"}
    registry = code / "handoff" / "eval_only_registry.json"
    if registry.exists():  # DR-02 layer 3 travels with the bundle (built on the laptop)
        env["CS419_EVAL_REGISTRY"] = str(registry)
    else:
        print("[kernel] WARNING: no eval-only registry in the bundle: PinPoint image-id check (layer 3) is off.")
    out = WORK / "out" / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    config = str(code / job["config"])
    if job.get("data") == "dev":
        data_dir, split = _find("corpus.json"), "val"
    else:
        data_dir, split = _cirr_root(), job["split"]

    shortlist = code / job["shortlist"] if job.get("shortlist") else None
    tune_ids = code / job["query_ids"] if job.get("query_ids") else None
    if shortlist is None:
        if job.get("data") == "dev":
            raise SystemExit("A dev verifier job needs --shortlist (from the retrieval owners).")
        work = out / "a0_work"
        query_ids = code / job["query_ids"] if job.get("query_ids") else None
        if query_ids is None:
            split_dir = out / "cirr_split"
            subprocess.run([sys.executable, "scripts/make_cirr_holdout.py", "--data-dir", str(data_dir),
                            "--output-dir", str(split_dir), "--tune-count", str(job["cirr_tune_count"]),
                            "--holdout-count", str(job["cirr_tune_count"])], check=True, cwd=code, env=env)
            query_ids = split_dir / "tune.json"
        tune_ids = query_ids
        subprocess.run([sys.executable, "scripts/run_retrieval.py", "--phase", "stage1", "--config", config,
                        "--dataset-type", "cirr", "--data-dir", str(data_dir), "--split", split,
                        "--index-dir", str(WORK / "out" / f"index_{split}"), "--output-dir", str(out / "a0_run"),
                        "--work-dir", str(work), "--top-k", "50"], check=True, cwd=code, env=env)
        shortlist = out / f"shortlist__{job['batch']}.jsonl"
        subprocess.run([sys.executable, "scripts/stage1_to_shortlist.py", "--work-dir", str(work),
                        "--pool-id", f"a0_{job['batch']}", "--query-ids", str(query_ids),
                        "--data-dir", str(data_dir), "--split", split, "--out", str(shortlist)],
                       check=True, cwd=code, env=env)
    else:
        shutil.copy2(shortlist, out / shortlist.name)
        shutil.copy2(f"{shortlist}.meta.json", out / f"{shortlist.name}.meta.json")

    k = max(1, _gpu_count())
    cmds = []
    for gpu in range(k):
        cmd = [sys.executable, "scripts/score_verifier_cache.py", "--config", config, "--shortlist", str(shortlist),
               "--data-dir", str(data_dir), "--split", split, "--scoring", job.get("scoring", "both"),
               "--batch", job["batch"], "--out-dir", str(out / "verifier"), "--shard", f"{gpu}/{k}"]
        if job.get("conditions"):
            cmd += ["--conditions", str(code / job["conditions"])]
        if job.get("limit"):
            cmd += ["--limit", str(job["limit"])]
        cmds.append(cmd)
    _run_all(cmds, code, env, out / "logs")

    # Model-free report on the tune labels, so no dataset is needed on the laptop.
    shards = sorted(str(p) for p in (out / "verifier").glob("verifier__*.jsonl"))
    cmd = [sys.executable, "scripts/eval_verifier.py", "--config", config, "--shortlist", str(shortlist),
           "--verifier", *shards, "--out-dir", str(out / "report"), "--subset", "tune"]
    labels = data_dir / "labels_tune.jsonl"
    if job.get("data") == "dev" and labels.exists():
        cmd += ["--labels", str(labels), "--data-dir", str(data_dir), "--sweep"]
    else:
        cmd += ["--data-dir", str(data_dir), "--split", split]
        if tune_ids is not None:
            cmd += ["--query-ids", str(tune_ids)]
            if job.get("conditions"):
                cmd.append("--sweep")
    if job.get("conditions"):
        cmd += ["--conditions", str(code / job["conditions"])]
    result = subprocess.run(cmd, cwd=code, env=env)
    if result.returncode != 0:
        print("[kernel] report step failed; the verifier cache is still in the output.")
    print(f"[kernel] verifier outputs in {out}")


def main() -> None:
    job = EMBEDDED_JOB or json.loads(Path(__file__).with_name("job.json").read_text(encoding="utf-8"))
    _install(job)
    _log_gpu()
    code = _code_dir()
    if job.get("kind") == "verifier":
        verifier_job(job, code)
        return
    cirr = _cirr_root()
    out = WORK / "out" / job["name"]
    cmd = [
        sys.executable, str(code / "scripts" / "kaggle_run.py"),
        "--config", str(code / job["config"]),
        "--dataset-type", job.get("dataset_type", "cirr"),
        "--data-dir", str(cirr),
        "--split", job["split"],
        "--index-dir", str(WORK / "out" / f"index_{job['split']}"),
        "--output-dir", str(out),
        "--top-k", str(job.get("top_k", 50)),
        "--shard", job.get("shard", "0/1"),
    ]
    if job.get("score_full_pool"):
        cmd.append("--score-full-pool")
    # Model weights go to /tmp: not part of the kernel output.
    subprocess.run(cmd, check=True, cwd=code, env={**os.environ, "HF_HOME": "/tmp/hf"})


if __name__ == "__main__":
    main()
