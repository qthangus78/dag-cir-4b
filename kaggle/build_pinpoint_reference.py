"""Build a private notebook for an explicitly selected PinPoint experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_wemm_rounds import (
    ACCELERATOR, BAO, BAO_QWEN, V2_CONFIGS, DOCKER_IMAGE, ENV, FILES, GALLERY_SLUG, LOCATE, MODULES,
    PAIR_SLUG, REPORT_SLUG, ROUNDS, RUNS, SETTINGS, SLUG as ROUNDS_SLUG, V2D, V12D, bootstrap, offline_install, replace, run_files,
    source_bundle, verify_notebook, write_notebook,
)
from lora_data import Row, read, sha

PREVIOUS = ROOT / "artifacts/kaggle/cs419-wemm-rounds-pinpoint/run-v1/wemm_rounds_pinpoint/pinpoint_DO_NOT_SUBMIT"
DATA = ROOT / "outputs/kaggle_pinpoint/v7-partition-input/pinpoint_gallery/pinpoint"
ROUND_BASELINE = PREVIOUS / "sample1000_round.jsonl"
V2D_VECTORS = V2D[0] / V2D[1] / "pinpoint_vectors_EVAL_ONLY"
EXECUTE = """
subprocess.run([sys.executable, "-B", "-c", RANK, json.dumps(PLACES), json.dumps(CHECKS)],
               cwd=CODE, env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(deps), str(CODE), str(CODE / "kaggle")])), check=True)
"""

BASELINE = "pinpoint_DO_NOT_SUBMIT/sample1000_top80.jsonl"
FULL_OUT = ROOT / "outputs/full_rounds"
CLUSTER_OUT = FULL_OUT / "clusters"
SHARED_OUT = FULL_OUT / "shared"
RANK = """
import json, sys
from pathlib import Path
from cluster_rounds import rank
rank({k: Path(p) for k, p in json.loads(sys.argv[1]).items()}, json.loads(sys.argv[2]),
     Path("/kaggle/temp/reference_eval"), Path("/kaggle/working"), mode=MODE_NAME)
"""


def gallery_ids() -> list[str]:
    """Return image IDs in the row order of the original V2-D gallery vectors."""
    return read(V2D_VECTORS / "ids.json")["gallery"]


def parse_mode() -> str:
    parser = argparse.ArgumentParser(description="Frozen PinPoint evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    modes = ("clusters", "shared", "full1", "full2")
    for mode in modes:
        group.add_argument("--" + mode.replace("_", "-"), dest="mode", action="store_const", const=mode)
    return parser.parse_args().mode


def build(*, mode: str) -> None:
    slug, title, output, purpose = {
        "clusters": ("cs419-voting-clusters", "CS419 Voting Clusters", CLUSTER_OUT,
                     "Original 50 + 20 on 1005 whole-cluster queries. Voting runs locally."),
        "shared": ("cs419-shared-rounds", "CS419 Shared Rounds", SHARED_OUT,
                   "Original 50 + 20 on the 988 queries excluded from voting."),
        **{f"full{n}": (f"cs419-full-rounds-{n}", f"CS419 Full Rounds {n}", FULL_OUT / f"part{n}",
                        f"Part {n} of 2: the same 50 + 20 search on the PinPoint queries that have no ranking yet. "
                        "Saves after every 300 queries. No validation or label access.") for n in (1, 2)},
    }[mode]
    runs = {
        "v2d": (*V2D[:2], [f for f in V2D[2] if f.startswith(("lora/", "pinpoint_vectors_EVAL_ONLY/"))]),
        "v12d": (*V12D[:2], [f for f in V12D[2] if f.startswith(("epoch_1/", "summary.json"))]),
        "rounds": (*ROUNDS["rounds"][:2], ("lock.json", BASELINE)),
    }
    runs["pair"] = (*RUNS["pair"][:2], ("pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl",))
    runs["v12d"][2].append("pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl")
    checks = run_files(runs)
    names = {name: key for key, (_, name, _) in runs.items()}
    names[PREVIOUS.parent.name] = "report"
    checks["report"] = {f"pinpoint_DO_NOT_SUBMIT/{name}": digest for name, digest in report_checks().items()}
    modules = ("round_scores", "cluster_rounds")
    command = RANK.replace("MODE_NAME", repr(mode))
    if mode.startswith("full"):
        modules += ("full_rounds",)
        command = command.replace("from cluster_rounds import rank", "from full_rounds import rank")
    fingerprint = write_replay(
        slug, title, output, purpose, workspace="pinpoint_reference", extra_modules=modules,
        needed=("wemm", "mirror", *runs), names=names, checks=checks, command=command,
    )
    print(slug, fingerprint)


def report_checks() -> dict[str, str]:
    return {name: sha(PREVIOUS / name) for name in ("sample1000_round.jsonl", "p_yes_pinpoint.jsonl")}


def write_replay(slug: str, title: str, output: Path, purpose: str, *, workspace: str,
                 extra_modules: tuple[str, ...], needed: tuple[str, ...], names: dict[str, str],
                 checks: Row, command: str) -> str:
    """Build and verify a private offline notebook using the frozen V2-D and V12-D scores."""
    files = {"model": FILES["model"]}
    locate = replace(LOCATE, ('for key, folder in (("photos", WORK / "photos"), ("model", WORK / "model")):',
                              'for key, folder in (("model", WORK / "model"),):'))
    sources = [BAO_QWEN, GALLERY_SLUG, "cs419-wemm-query-lora-v2d", "cs419-reranker-lora-v12d"]
    if "rounds" in needed:
        sources.append(ROUNDS_SLUG)
    sources.extend((PAIR_SLUG, REPORT_SLUG))
    if "report" not in needed:
        locate += '\nPLACES["report"] = str(FOUND["report"])\n'
    modules = (*MODULES, "wemm_v12d_eval", "wemm_rounds_eval", *extra_modules)
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS),
                                         *(ROOT / "kaggle" / f"{n}.py" for n in modules)))
    env = ENV.split("offline, =")[0].replace("cir_reranker", workspace)
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")',
                                         'manifest, = FOUND["manifest"]'))
    folder = output / "private"
    compile(command, "<rank>", "exec")
    write_notebook(folder, slug, title, [
        ("markdown", "purpose", f"Evaluation only. {purpose} No training or label access."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"FILES = {files!r}\nNEEDED = {needed!r}\nRUN_NAMES = {names!r}\n" + locate),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "rank", f"CHECKS = {checks!r}\nRANK = {command!r}\n" + EXECUTE),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{slug}",
       dataset_sources=[f"{BAO}/cs419-wemm-v2b-model"],
       kernel_sources=[f"{BAO}/{k}" for k in sources])
    verify_notebook(folder, slug, fingerprint, BAO)
    return fingerprint


if __name__ == "__main__":
    build(mode=parse_mode())
