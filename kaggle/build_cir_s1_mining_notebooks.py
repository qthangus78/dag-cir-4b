"""Build private Kaggle bundles for the frozen 1,200-query CIRR mining run."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import pprint
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

from cir_notebook import BOOTSTRAP, DOCKER_IMAGE, ROOT, notebook_document
from cir_labels_core import digest, file_hash, read_json, write_json
from cir_s1_mining import RERANKER_MODEL, RERANKER_REVISION, S1_MODEL, S1_REVISION, frozen_ids, load_train

OWNER = "thngtrnnhquc"
S1_SLUG = "cirr-bge-vl-mllm-s1-1200"
RERANK_SLUG = "cirr-bge-s1-qwen-rerank-8b-1200"
ACCELERATOR = "NvidiaRtxPro6000"
COMPETITION = "generalist-gaming-agent"
INPUT_SLUGS = {"s1": "cirr-mining-s1-inputs", "rerank": "cirr-mining-rerank-8b-inputs"}
DEFAULT_COHORT = ROOT / "artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1"
S1_QUERIES_SHA256 = "c1cd4fd3f46e7c89aca7b74837933ebfd1ad97da9321690a92f0d8915eb4a03c"
COHORT_PREFIX = "artifacts/kaggle/cir-dsg-labels-full/cpu-resume-check/mining/"
COHORT_SHA256 = "8f3c07f7f22f01dfeee54acc0d07dd7c24ab394af9abb1762bc866cf2210f85b"
MODULES = ("cir_labels_core.py", "cir_s1_dataset.py", "cir_s1_mining.py", "lora_vision.py", "s1_throughput.py")
SHARED = ("src/__init__.py", "src/data/__init__.py", "src/data/cirr_dataset.py", "src/data/schemas.py",
          "src/models/__init__.py", "src/models/backbones.py", "src/models/param_auditor.py",
          "src/models/reranker.py", "src/indexing/__init__.py", "src/indexing/faiss_index.py")
WHEEL_REQUIREMENTS = ["transformers==4.57.6", "accelerate==1.12.0", "faiss-cpu==1.12.0", "qwen-vl-utils==0.0.14",
                      "sentencepiece==0.2.1", "huggingface-hub==0.36.2", "tokenizers>=0.22,<=0.23",
                      "av", "safetensors", "regex", "hf-xet"]
STAGE_INPUTS = """import json
import subprocess
from huggingface_hub import snapshot_download

root = Path('/kaggle/working/cirr_mining_inputs')
snapshot = root / 'checkpoint'
model, revision = CONFIG['model'], CONFIG['revision']
rules = ['*.safetensors', '*.json', '*.jinja', '*.txt', 'tokenizer.model']
snapshot_download(model, revision=revision, local_dir=snapshot, allow_patterns=rules)
files = {p.relative_to(snapshot).as_posix(): p.stat().st_size for p in snapshot.rglob('*')
         if p.is_file() and '.cache' not in p.relative_to(snapshot).parts}
if not files.get('config.json') or sum(size for name, size in files.items() if name.endswith('.safetensors')) < 10 ** 9:
    raise RuntimeError(f'Incomplete model download for {model}')
subprocess.check_call([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--no-deps',
                       '--python-version', '3.13', '--implementation', 'cp', '--abi', 'cp313',
                       '--platform', 'manylinux_2_28_x86_64', '--platform', 'manylinux2014_x86_64',
                       '--platform', 'manylinux_2_17_x86_64', '--dest', str(root / 'wheels'), *CONFIG['wheels']])
(root / 'model_manifest.json').write_text(json.dumps({'model': model, 'revision': revision, 'files': files}),
                                         encoding='utf-8')
print(f'Staged {model} and {len(list((root / "wheels").glob("*.whl")))} wheels', flush=True)
"""
ENVIRONMENT = """import subprocess
from cir_s1_mining import require_rtx_pro_6000
require_rtx_pro_6000()
wheelhouses = sorted(path for path in Path('/kaggle/input').rglob('cirr_mining_inputs/wheels') if path.is_dir())
if len(wheelhouses) != 1:
    raise RuntimeError(f'Expected one mounted model wheelhouse, found {wheelhouses}')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--disable-pip-version-check',
                       '--find-links', str(wheelhouses[0]), '-q', 'transformers==4.57.6', 'accelerate==1.12.0',
                       'faiss-cpu==1.12.0', 'qwen-vl-utils==0.0.14', 'sentencepiece==0.2.1'])
from cir_s1_mining import run
run(CONFIG)
"""


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def throughput_settings() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((ROOT / "configs/s1_mining.yaml").read_text(encoding="utf-8"))


def assemble_notebook(config: dict, modules: dict, intro: str, entry: str) -> dict:
    settings = "CONFIG = " + pprint.pformat(config, sort_dicts=False, width=100)
    source = "\n".join(f"write_module({name!r}, {body!r})" for name, body in modules.items())
    return notebook_document([
        ("markdown", "title", intro),
        ("code", "settings", settings),
        ("code", "bootstrap", BOOTSTRAP),
        ("code", "modules", source),
        ("code", "run", entry),
    ])


def write_inputs_bundle(directory: Path, phase: str, model: str, revision: str) -> None:
    slug = INPUT_SLUGS[phase]
    filename = f"{slug}.ipynb"
    write_json(directory / "kernel-metadata.json", {
        "id": f"{OWNER}/{slug}", "title": "CIRR Mining S1 Inputs" if phase == "s1" else "CIRR Mining Rerank 8B Inputs",
        "code_file": filename,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
        "enable_tpu": False, "enable_internet": True,
    })
    write_json(directory / filename, assemble_notebook(
        {"model": model, "revision": revision, "wheels": WHEEL_REQUIREMENTS}, {},
        "# Prepare pinned public model weights and offline wheels for CIRR mining\n", STAGE_INPUTS,
    ))


def load_cohort(source: Path, dataset: Any, data_id: str) -> tuple[list[str], str]:
    """Verify the S1 query list or read an original snapshot supplied by the caller."""
    if source.is_dir():
        snapshot = source / "queries.jsonl"
        manifest = read_json(source / "manifest.json")
        if manifest["cirr_train_id"] != data_id:
            raise ValueError("Local CIRR train metadata differs from the frozen cohort source")
        query_sha = file_hash(snapshot)
        if source.resolve() == DEFAULT_COHORT.resolve() or "cohort_sha256" in manifest and "queries_sha256" in manifest:
            # S1 v4 stores only the CIRR rows. Its original cohort digest also covers the other sources.
            if (query_sha != S1_QUERIES_SHA256 or manifest.get("queries_sha256") != query_sha
                    or manifest.get("cohort_sha256") != COHORT_SHA256):
                raise ValueError("S1 query list differs from the frozen CIRR train cohort")
            return frozen_ids(snapshot, dataset), COHORT_SHA256
        return frozen_ids(snapshot, dataset), query_sha

    with ZipFile(source) as archive:
        manifest = json.loads(archive.read(COHORT_PREFIX + "manifest.json"))
        # The Windows backup has CRLF, while S1 pinned the LF version.
        content = archive.read(COHORT_PREFIX + "queries.jsonl").replace(b"\r\n", b"\n")
    if manifest["cirr_train_id"] != data_id or sha256(content).hexdigest() != COHORT_SHA256:
        raise ValueError("Archived cohort differs from the frozen CIRR train snapshot")
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "queries.jsonl"
        snapshot.write_bytes(content)
        return frozen_ids(snapshot, dataset), COHORT_SHA256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--cirr-root", type=Path, default=ROOT / "data/CIRR")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT,
                        help="S1 v4 directory, original snapshot directory or original December 9 ZIP")
    parser.add_argument("--s1-batch-size", type=int, default=8)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--optimized", action="store_true", help="Use VRAM tiers instead of fixed batches")
    parser.add_argument("--s1-manifest", type=Path, help="Pin reranking to a downloaded S1 manifest")
    args = parser.parse_args()
    if min(args.s1_batch_size, args.rerank_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    sys.path.insert(0, str(ROOT))
    dataset, _, data_id = load_train(args.cirr_root.resolve())
    ids, cohort_sha = load_cohort(args.cohort, dataset, data_id)
    if args.s1_manifest:
        s1 = read_json(args.s1_manifest)
        if (s1["cirr_train_id"], s1["cohort_sha256"], s1["s1_revision"]) != (
            data_id, cohort_sha, S1_REVISION,
        ):
            raise ValueError("Pinned S1 manifest does not match the frozen CIRR train cohort")
    code = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in MODULES}
    code.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    config = {
        "query_ids": ids, "cirr_train_id": data_id, "cohort_sha256": cohort_sha,
        "throughput": throughput_settings() if args.optimized else None,
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "source_snapshot": digest([code, ENVIRONMENT]),
    }
    phases = (("s1", S1_SLUG, args.s1_batch_size, []),
              ("rerank", RERANK_SLUG, args.rerank_batch_size, [f"{OWNER}/{S1_SLUG}"]))
    write_inputs_bundle(args.bundle_dir / "inputs-s1", "s1", S1_MODEL, S1_REVISION)
    write_inputs_bundle(args.bundle_dir / "inputs-rerank", "rerank", RERANKER_MODEL, RERANKER_REVISION)
    for phase, slug, batch, dependencies in phases:
        out = args.bundle_dir / phase
        filename = f"{slug}.ipynb"
        write_json(out / "kernel-metadata.json", {
            "id": f"{OWNER}/{slug}",
            "title": "CIRR BGE VL MLLM S1 1200" if phase == "s1" else "CIRR BGE S1 Qwen Rerank 8B 1200",
            "code_file": filename, "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": ACCELERATOR,
            "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
            "dataset_sources": ["anhngzv/cirr-cir"], "kernel_sources": [f"{OWNER}/{INPUT_SLUGS[phase]}", *dependencies],
        })
        phase_config = {**config, "phase": phase, "batch_size": batch}
        if phase == "rerank" and args.s1_manifest:
            phase_config["s1_manifest_sha256"] = file_hash(args.s1_manifest)
        write_json(out / filename, assemble_notebook(
            phase_config, code,
            "# CIRR train candidate mining\n\nFrozen 1,200-query cohort for offline candidate review.\n", ENVIRONMENT,
        ))
    print(f"Built both private notebooks for {len(ids)} frozen CIRR train queries")


if __name__ == "__main__":
    main()
