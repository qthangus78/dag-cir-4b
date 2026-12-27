"""Build a private offline Kaggle notebook to benchmark V10 on saved WeMM candidates.

    python kaggle/build_wemm_pinpoint.py --owner thngtrnnhquc --replay outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint

This writes local files only. The notebook does not run Stage 1 or read labels.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import (
    ACCELERATOR, ADAPTER, COMPETITION, GALLERY_SLUG, adapter_spec, write_notebook,
)
from build_reranker_lora import peft_wheel
from build_shared_qwen_benchmark import INPUT_SLUG as BENCHMARK_INPUTS, PACKAGES, REPLAY_SETUP
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE

WORK, CONFIG, PIPELINE = ROOT / "outputs/wemm_pinpoint", ROOT / "configs/wemm_trial.yaml", "configs/shared_qwen_lora_v10_d100.yaml"


def runtime_bundle() -> tuple[str, str]:
    code = ROOT / "kaggle"
    names = ("v10_replay", "wemm_trial", "wemm_data", "vocab_prune", "embed_lora", "embed_lora_plan",
             "lora_data", "lora_v10_plan", "lora_vision", "pinpoint_gallery")
    return source_bundle((CONFIG, ROOT / PIPELINE, *(code / f"{name}.py" for name in names)))


REPLAY = """
import yaml
sys.path.insert(0, str(CODE / "kaggle"))
from pinpoint_gallery import MANIFEST, extract_gallery
from v10_replay import replay

mirror, = [p.parent for p in INPUT.rglob(MANIFEST)]
root = Path("/kaggle/temp/pinpoint")
extract_gallery(mirror, root)
raw = lzma.decompress(base64.b85decode(PAIRS))
if hashlib.sha256(raw).hexdigest() != PAIRS_SHA:
    raise ValueError("Damaged WeMM workload")
replay(root, json.loads(raw), ADAPTER_DIR, yaml.safe_load((CODE / "configs/wemm_trial.yaml").read_bytes()),
       WORK / "run", Path("/kaggle/working/wemm_replay"),
       {"source_sha256": SOURCE_SHA, "git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY, "pairs_sha256": PAIRS_SHA})
"""


def replay_data(previous: Path) -> bytes:
    """Keep the original query and shortlist order. Do not package scores or labels."""
    report = json.loads((previous / "run.json").read_bytes())
    ids = sorted(json.loads((previous / "gallery_ids.json").read_bytes()))
    index = {i: n for n, i in enumerate(ids)}
    with (previous / "p_yes_new.jsonl").open(encoding="utf-8") as stream:
        keys = {(q, i) for q, i, _ in map(json.loads, stream)}
    rows = []
    with (previous / "wemm_stage1.jsonl").open(encoding="utf-8") as stream:
        for r in map(json.loads, stream):
            q = r["query_id"]
            new = [index[i] for i in r["candidate_ids"] if (q, i) in keys]
            rows.append([q, r["canonical_text"], [index[i] for i in r["reference_ids"]], new])
    if (not report["complete"] or len(rows) != report["queries"] or len(index) != report["gallery"]
            or not (sum(len(row[3]) for row in rows) == len(keys) == report["new_pairs"] > 0)):
        raise ValueError("Incomplete WeMM replay inputs")
    return json.dumps({"rows": rows, "gallery_missing": report["gallery_missing"],
                       "gallery_sha256": hashlib.sha256("".join(ids).encode()).hexdigest(),
                       "previous_source": report["source_sha256"]}, separators=(",", ":")).encode()


def build_replay(owner: str, previous: Path, work: Path = WORK) -> dict[str, object]:
    folder, slug = work / "replay", "cs419-wemm-v10-vision-cache"
    reranker = yaml.safe_load((ROOT / PIPELINE).read_bytes())["reranker"]
    models = {reranker["model_name"]: reranker["revision"]}
    bundle, fingerprint = runtime_bundle()
    raw = replay_data(previous)
    digest = hashlib.sha256(raw).hexdigest()
    payload = base64.b85encode(lzma.compress(raw)).decode()
    write_notebook(folder, owner, slug, "CS419 WeMM V10 Vision Cache", [
        ("markdown", "purpose", "Replay only new WeMM pairs with frozen V10. Evaluation only, no labels or submission."),
        ("code", "settings", f"MODELS = {models!r}\nPACKAGES = {PACKAGES!r}\nPAIRS_SHA = {digest!r}\nPAIRS = {payload!r}\n"),
        ("code", "setup", REPLAY_SETUP),
        ("code", "adapter", f"ADAPTER_SHA = {adapter_spec(PIPELINE)['sha256']!r}\n" + peft_wheel() + ADAPTER),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", REPLAY),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=[COMPETITION], kernel_sources=[f"{owner}/{s}" for s in (BENCHMARK_INPUTS, GALLERY_SLUG, "cir-reranker-lora-v10")])
    size = (folder / f"{slug}.ipynb").stat().st_size
    if size >= 1_000_000:
        raise ValueError(f"Replay notebook too large: {size}")
    return {"source_sha256": fingerprint, "pairs_sha256": digest, "bytes": size, "folder": str(folder)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", required=True, help="Kaggle account with the gallery, checkpoint bundle and V10 adapter.")
    parser.add_argument("--replay", type=Path, required=True, help="Directory containing a completed WeMM run.")
    args = parser.parse_args()
    print(json.dumps(build_replay(args.owner, args.replay), indent=1))
