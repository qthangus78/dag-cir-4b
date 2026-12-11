"""CLI Script: build the Kaggle upload bundle (code dataset + kernel) for one job.

Writes, without uploading anything:
  <out>/code/    src/, scripts/, configs/, requirements.txt + dataset-metadata.json
  <out>/kernel/  kaggle/kernel_entry.py (job embedded) + job.json copy + kernel-metadata.json
and prints the `kaggle` commands that upload them (private dataset, private kernel,
GPU + internet on; models are downloaded from the public Hugging Face hub).

The CIRR images come from the public Kaggle mirror `anhngzv/cirr-cir`
(declared in docs/report/README.md). No dataset, checkpoint or secret is bundled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CIRR_MIRROR = "anhngzv/cirr-cir"
MIN_PINPOINT_REGISTRY = 1000  # PinPoint has ~110k images; fewer = demo/test registry
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.local.*")


def _write_script(src: Path, dst: Path, job: dict) -> None:
    """Copy a kernel script with `job` embedded: Kaggle uploads only the code file of a script kernel."""
    marker = "EMBEDDED_JOB: dict | None = None"
    text = src.read_text(encoding="utf-8")
    if text.count(marker) != 1:
        raise SystemExit(f"{src} has no single '{marker}' line to embed the job into.")
    dst.write_text(text.replace(marker, f"EMBEDDED_JOB: dict | None = json.loads({json.dumps(json.dumps(job))})"),
                   encoding="utf-8")
    (dst.parent / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")  # readable copy


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Kaggle code dataset + kernel for one job.")
    p.add_argument("--username", required=True, help="Your Kaggle username (owner of the dataset/kernel).")
    p.add_argument("--name", required=True, help="Job name, e.g. p1fp16_val_shard0of14.")
    p.add_argument("--config", required=True, help="Config path relative to the repo, e.g. configs/....yaml.")
    p.add_argument("--split", default="val", choices=["val", "test1"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--score-full-pool", action="store_true")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--code-slug", default="cs419-cir-code")
    p.add_argument("--kernel-slug", default="cs419-cir-run")
    p.add_argument("--machine-shape", default="NvidiaTeslaT4",
                   help="Kaggle accelerator: NvidiaTeslaT4 (T4 x2, fp16 configs) or NvidiaRtxPro6000 (bf16).")
    p.add_argument("--competition", default=None,
                   help="Competition slug attached to the kernel (needed for competition-only accelerators).")
    p.add_argument("--offline-deps", default=None,
                   help="'<owner>/<slug>' of a `--job deps` kernel: run with internet off, installing wheels "
                        "and loading weights from that kernel's output.")
    p.add_argument("--out", default=str(ROOT / "outputs" / "kaggle_bundle"))
    # --job verifier: scripts/score_verifier_cache.py on a shortlist (docs/handoff/verifier-gpu-runbook.md).
    # --job deps: CPU kernel with internet that downloads wheels + weights for --offline-deps.
    p.add_argument("--job", choices=["pipeline", "verifier", "deps"], default="pipeline")
    p.add_argument("--shortlist", default=None, help="verifier: shortlist file (+ .meta.json). "
                   "Omitted on CIRR: the kernel builds an A0 shortlist itself.")
    p.add_argument("--conditions", default=None, help="verifier: condition-split file (+ .meta.json).")
    p.add_argument("--query-ids", default=None, help="verifier: JSON list of CIRR val query ids for the A0 pool.")
    p.add_argument("--cirr-tune-count", type=int, default=100,
                   help="verifier without --query-ids: tune queries drawn by make_cirr_holdout.py (seed 42).")
    p.add_argument("--scoring", choices=["holistic", "per_condition", "both"], default="both")
    p.add_argument("--batch", default=None, help="verifier: batch prefix (default: --name).")
    p.add_argument("--limit", type=int, default=None, help="verifier: first N queries per GPU (timing probe).")
    p.add_argument("--dev-dataset", default=None,
                   help="verifier on the dev set: '<owner>/<slug>' Kaggle dataset with corpus.json + queries.json.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    if not (ROOT / args.config).is_file():
        raise SystemExit(f"Config not found: {args.config}")
    out = Path(args.out).resolve()
    bases = (ROOT / "outputs", Path(tempfile.gettempdir()).resolve())
    if not any(out != base and out.is_relative_to(base) for base in bases):
        raise SystemExit(f"--out must be a folder strictly inside outputs/ (it is wiped first): {out}")
    code, kernel = out / "code", out / "kernel"
    shutil.rmtree(out, ignore_errors=True)
    if args.job == "deps":
        return _deps_bundle(args, kernel, out)
    if args.offline_deps and "/" not in args.offline_deps:
        raise SystemExit("--offline-deps must be '<owner>/<slug>' of a `--job deps` kernel.")
    for sub in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / sub, code / sub, ignore=IGNORE)
    shutil.copy2(ROOT / "requirements.txt", code / "requirements.txt")
    (code / "dataset-metadata.json").write_text(
        json.dumps(
            {"title": args.code_slug, "id": f"{args.username}/{args.code_slug}", "licenses": [{"name": "other"}]},
            indent=2,
        ),
        encoding="utf-8",
    )

    kernel.mkdir(parents=True)
    handoff: dict[str, str] = {}
    if args.job == "verifier":
        for key in ("shortlist", "conditions", "query_ids"):
            src = getattr(args, key)
            if src is None:
                continue
            src_path = Path(src)
            if not src_path.is_file():
                raise SystemExit(f"--{key.replace('_', '-')} not found: {src}")
            files = [src_path] + ([Path(f"{src}.meta.json")] if key != "query_ids" else [])
            for f in files:
                if not f.is_file():
                    raise SystemExit(f"Missing {f} (hand-off files travel with their meta).")
                (code / "handoff").mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, code / "handoff" / f.name)
            handoff[key] = f"handoff/{src_path.name}"
        if args.dev_dataset is None and args.conditions is not None and args.shortlist is None:
            raise SystemExit("Conditions without a shortlist: give --shortlist too.")
        # DR-02: the kernel scores for tuning, so the training-data guard applies here too.
        sys.path.insert(0, str(ROOT))
        from src.data.schemas import DatasetSplitGuard

        if args.dev_dataset:
            DatasetSplitGuard.assert_trainable("dev-dataset", args.dev_dataset)
        registry = DatasetSplitGuard.registry_path()
        if registry.exists():
            (code / "handoff").mkdir(parents=True, exist_ok=True)
            shutil.copy2(registry, code / "handoff" / "eval_only_registry.json")
            n_ids = len(DatasetSplitGuard._load_registry(registry))
            print(f"[kaggle_package] eval-only registry bundled: {n_ids} image fingerprints ({registry}).")
            if n_ids < MIN_PINPOINT_REGISTRY:
                print(f"[kaggle_package] WARNING: fewer than {MIN_PINPOINT_REGISTRY} fingerprints: this registry "
                      "does not cover PinPoint (~110k images), so the kernel's image-id check (layer 3) does "
                      "not protect it. Run `python -m src.data.pinpoint_dataset data/pinpoint` once if you have it.")
        else:
            print("[kaggle_package] WARNING: no eval-only registry on this machine (PinPoint not registered "
                  "yet): the kernel cannot run the image-id check. Register PinPoint first if you have it.")
    job = {
        "name": args.name,
        "config": args.config.replace("\\", "/"),
        "dataset_type": "cirr",
        "split": args.split,
        "shard": args.shard,
        "score_full_pool": bool(args.score_full_pool),
        "top_k": args.top_k,
        "kind": args.job,
        "offline": bool(args.offline_deps),
    }
    if args.job == "verifier":
        job.update(
            {
                **handoff,
                "scoring": args.scoring,
                "batch": args.batch or args.name,
                "limit": args.limit,
                "cirr_tune_count": args.cirr_tune_count,
                "data": "dev" if args.dev_dataset else "cirr",
            }
        )
    _write_script(ROOT / "kaggle" / "kernel_entry.py", kernel / "kernel_entry.py", job)
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.username}/{args.kernel_slug}",
                "title": args.kernel_slug,
                "code_file": "kernel_entry.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": not args.offline_deps,
                "machine_shape": args.machine_shape,
                "dataset_sources": [f"{args.username}/{args.code_slug}", args.dev_dataset or CIRR_MIRROR],
                "competition_sources": [args.competition] if args.competition else [],
                "kernel_sources": [args.offline_deps] if args.offline_deps else [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    kid = f"{args.username}/{args.kernel_slug}"
    print(f"[kaggle_package] bundle in {out}  (job: {json.dumps(job)})")
    print("Upload (first time `datasets create`, afterwards `datasets version -m <msg>`):")
    print(f"  kaggle datasets create -p {code} --dir-mode zip")
    print(f"  kaggle kernels push -p {kernel} --accelerator {args.machine_shape}")
    print(f"  kaggle kernels status {kid}")
    print(f"  kaggle kernels output {kid} -p outputs/kaggle_runs/{args.name}")
    return out


def _deps_bundle(args: argparse.Namespace, kernel: Path, out: Path) -> Path:
    """CPU kernel (internet on) that saves the pinned wheels + the config's HF weights."""
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location("kernel_entry", ROOT / "kaggle" / "kernel_entry.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    models = [cfg["retriever"]["backbone_name"], cfg["reranker"]["model_name"]]
    if any("/" not in m for m in models):
        raise SystemExit(f"Config {args.config} names a local/fallback model {models}: nothing to download.")
    kernel.mkdir(parents=True)
    _write_script(ROOT / "kaggle" / "offline_deps.py", kernel / "offline_deps.py",
                  {"pinned": entry.PINNED, "models": models})
    kid = f"{args.username}/{args.kernel_slug}"
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kid,
                "title": args.kernel_slug,
                "code_file": "offline_deps.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_internet": True,
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[kaggle_package] deps bundle in {out}  (models: {models})")
    print(f"  kaggle kernels push -p {kernel}")
    print(f"  kaggle kernels status {kid}")
    print(f"Then package the GPU job with --offline-deps {kid}.")
    return out


if __name__ == "__main__":
    main()
