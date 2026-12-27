"""Write the three private Kaggle notebooks that run shared Qwen on PinPoint.

    inputs   CPU, Internet on   pinned Qwen checkpoints + wheels (same cell as the CIRR benchmark)
    gallery  CPU, Internet on   PinPoint release + 109,600 images as ZIP shards (kaggle/pinpoint_gallery.py)
    run      RTX PRO 6000, Internet off   gallery index, Stage 1, verifier + fusion (kaggle/pinpoint_shared_qwen.py)

The run notebook mounts the two others through kernel_sources. With --resume-from it
also mounts an earlier run's output to reuse its gallery index, Stage 1 and the
Stage 2 lines already written. A config with `reranker.adapter` also needs
--adapter-from, the notebook whose output holds the adapter, or --adapter-dataset,
a private dataset with the same files. --part 1/2 and --part 2/2 write two run
notebooks that share the queries. See docs/handoff/pinpoint-kaggle-runbook.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from build_reranker_lora import peft_wheel
from build_shared_qwen_benchmark import MODELS, PACKAGES, PREPARE, SETUP
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT, notebook_document

ACCELERATOR = "NvidiaRtxPro6000"
COMPETITION = "generalist-gaming-agent"
OWNER = "tnina2612"
INPUT_SLUG = "cs419-shared-qwen-inputs"
GALLERY_SLUG = "cs419-pinpoint-gallery"
RUN_SLUG = "cs419-pinpoint-shared-qwen"
OUTPUT = ROOT / "outputs/kaggle_pinpoint"
RUN_TIMEOUT_SECONDS = 32_400
DEFAULT_CONFIG = "configs/shared_qwen_huy_phuc.yaml"
STAGE2_BUDGET_SECONDS = 25_200  # stop Stage 2 after 7 h so Kaggle can still save the output

GALLERY_RUN = '''import runpy
from pathlib import Path

gallery = runpy.run_path("/kaggle/temp/pinpoint_gallery.py")
gallery["build"](Path("/kaggle/working/pinpoint_gallery"), workers=WORKERS)
'''
RUN = '''import runpy
from src.submission.config_trace import load_traced_config

sys.path.insert(0, str(CODE / "kaggle"))

gallery = runpy.run_path(str(CODE / "kaggle/pinpoint_gallery.py"))
mirrors = sorted(p.parent for p in INPUT.rglob(gallery["MANIFEST"]))
if len(mirrors) != 1:
    raise RuntimeError(f"Expected one PinPoint gallery mirror, found {mirrors}")
PINPOINT = Path("/kaggle/temp/pinpoint")
mirror = gallery["extract_gallery"](mirrors[0], PINPOINT)
print(f"PinPoint {mirror['commit'][:12]}: {mirror['downloaded']:,} images extracted", flush=True)

cfg, trace = load_traced_config(CONFIG, root=CODE)
cfg["retriever"]["image_loader_workers"] = IMAGE_LOADER_WORKERS
cfg["reranker"].update(batch_size=RERANK_BATCH_SIZE, prefetch_batches=True)
if cfg["reranker"].get("adapter"):
    cfg["reranker"]["adapter"]["path"] = str(ADAPTER_DIR)
runtime = runpy.run_path(str(CODE / "kaggle/pinpoint_shared_qwen.py"))
run = runtime["run_pinpoint"](PINPOINT, Path("/kaggle/working/pinpoint_shared_qwen"), cfg, {
    "source_sha256": SOURCE_SHA, "git_commit": GIT_COMMIT, "git_dirty": GIT_DIRTY,
    "checkpoint_manifest_sha256": hashlib.sha256(inputs[0].read_bytes()).hexdigest(),
    "gallery_manifest": mirror["commit"], "kaggle_resume_from": RESUME_FROM, **trace,
}, code_root=CODE,
   query_batch_size=QUERY_BATCH_SIZE, query_limit=QUERY_LIMIT,
   resume_root=INPUT if RESUME_FROM else None, stage2_budget_seconds=STAGE2_BUDGET_SECONDS, part=PART)
'''


ADAPTER = '''
import base64
import lzma


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


WORK.mkdir(parents=True, exist_ok=True)
wheel = WORK / WHEEL
wheel.write_bytes(lzma.decompress(base64.b64decode(WHEEL_BYTES, validate=True)))
if digest(wheel) != PEFT_SHA:
    raise ValueError("Damaged PEFT wheel")
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", str(wheel)])
matches = [p.parent for p in INPUT.rglob("adapter_model.safetensors") if digest(p) == ADAPTER_SHA]
if not matches:
    raise FileNotFoundError(f"No mounted adapter has SHA-256 {ADAPTER_SHA}")
ADAPTER_DIR = matches[0]
print(f"Adapter {ADAPTER_DIR}", flush=True)
'''


def run_bundle_paths(config: str = DEFAULT_CONFIG) -> tuple[Path, ...]:
    """List the runtime, gallery helper, builder and YAML for source verification."""
    return (ROOT / "kaggle/pinpoint_shared_qwen.py", ROOT / "kaggle/pinpoint_gallery.py",
            Path(__file__).resolve(), ROOT / config)


def adapter_spec(config: str) -> dict[str, object] | None:
    """`reranker.adapter` of the pipeline YAML, if the method uses one."""
    return yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))["reranker"].get("adapter")


def write_notebook(directory: Path, owner: str, slug: str, title: str,
                   cells: list[tuple[str, str, str]], **metadata: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{slug}.ipynb"
    for kind, name, source in cells:
        if kind == "code":
            compile(source, f"<notebook {name}>", "exec")
    (directory / filename).write_text(json.dumps(notebook_document(cells), ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    settings = {"id": f"{owner}/{slug}", "title": title, "code_file": filename, "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                **metadata}
    (directory / "kernel-metadata.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return directory


def write_inputs(directory: Path, owner: str) -> Path:
    return write_notebook(directory, owner, INPUT_SLUG, "CS419 Shared Qwen Inputs", [
        ("code", "settings", f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\n"),
        ("code", "prepare", PREPARE),
    ], enable_internet=True)


def write_gallery(directory: Path, owner: str, workers: int) -> Path:
    module = (ROOT / "kaggle/pinpoint_gallery.py").read_text(encoding="utf-8")
    # The module is written to disk and run from there so its __main__ guard stays inert.
    writer = f"from pathlib import Path\nPath('/kaggle/temp').mkdir(exist_ok=True)\nPath('/kaggle/temp/pinpoint_gallery.py').write_text({module!r}, encoding='utf-8')\n"
    return write_notebook(directory, owner, GALLERY_SLUG, "CS419 PinPoint Gallery", [
        ("markdown", "title", "# PinPoint gallery mirror\n\nEvaluation-only (DR-02). Data CC BY 4.0, images CC BY 2.0."),
        ("code", "settings", f"WORKERS = {workers}\n"),
        ("code", "module", writer),
        ("code", "download", GALLERY_RUN),
    ], enable_internet=True)


def write_run(directory: Path, owner: str, slug: str, *, query_limit: int | None, resume_from: str | None,
              rerank_batch_size: int, query_batch_size: int, config: str = DEFAULT_CONFIG,
              adapter_from: str | None = None, adapter_dataset: str | None = None,
              part: tuple[int, int] | None = None) -> Path:
    payload, fingerprint = source_bundle(run_bundle_paths(config))
    sources = [f"{owner}/{INPUT_SLUG}", f"{owner}/{GALLERY_SLUG}", *filter(None, (resume_from, adapter_from))]
    adapter = adapter_spec(config)
    adapter_cells = [("code", "adapter", f"ADAPTER_SHA = {adapter['sha256']!r}\n" + peft_wheel() + ADAPTER)] if adapter else []
    settings = (f"MODELS = {MODELS!r}\nPACKAGES = {PACKAGES!r}\nCONFIG = {config!r}\n"
                f"QUERY_BATCH_SIZE = {query_batch_size}\nRERANK_BATCH_SIZE = {rerank_batch_size}\n"
                f"IMAGE_LOADER_WORKERS = 4\nQUERY_LIMIT = {query_limit!r}\n"
                f"PART = {part!r}\nRESUME_FROM = {resume_from!r}\nSTAGE2_BUDGET_SECONDS = {STAGE2_BUDGET_SECONDS}\n")
    title = slug.replace("-", " ").title()  # Kaggle derives the slug from the title
    return write_notebook(directory, owner, slug, title, [
        ("markdown", "title", "# PinPoint, shared Qwen\n\nGallery index, Stage 1, verifier and fusion. "
         "Labels are not scored here (DR-02)."),
        ("code", "settings", settings),
        ("code", "setup", SETUP),
        *adapter_cells,
        ("code", "pipeline-source", bootstrap(payload, fingerprint)),
        ("code", "run", RUN),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR,
       docker_image=DOCKER_IMAGE,
       competition_sources=[COMPETITION], kernel_sources=sources,
       dataset_sources=[adapter_dataset] if adapter_dataset else [])


def query_part(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError("expected I/N with 1 <= I <= N, e.g. 1/2")
    return int(index), int(count)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", default=OWNER, help="Kaggle username that owns the three notebooks.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--slug", default=RUN_SLUG, help="Slug of the RTX run notebook.")
    parser.add_argument("--query-limit", type=int, help="Smoke test: only the first N queries (full gallery).")
    parser.add_argument("--resume-from", help="owner/slug of an earlier run notebook whose output to reuse.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Pipeline YAML, relative to the repo root.")
    parser.add_argument("--adapter-from", help="owner/slug of the training notebook that saved the reranker adapter.")
    parser.add_argument("--adapter-dataset", help="owner/slug of a private dataset with the adapter, instead of --adapter-from.")
    parser.add_argument("--part", type=query_part, help="I/N: run only every N-th query, starting at query I.")
    parser.add_argument("--rerank-batch-size", type=int, default=25)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--gallery-workers", type=int, default=32)
    args = parser.parse_args(argv)
    if args.query_limit is not None and args.query_limit < 1:
        parser.error("--query-limit must be positive")
    if args.resume_from and "/" not in args.resume_from:
        parser.error("--resume-from needs owner/slug")
    if not (ROOT / args.config).is_file():
        parser.error(f"--config {args.config} does not exist")
    if bool(args.adapter_from) + bool(args.adapter_dataset) != bool(adapter_spec(args.config)):
        parser.error("--adapter-from or --adapter-dataset owner/slug is required exactly when the config has reranker.adapter")
    if args.part and args.query_limit:
        parser.error("--part and --query-limit cannot be combined")
    if args.resume_from == f"{args.owner}/{args.slug}":
        parser.error("--resume-from must name another notebook than --slug")
    folders = [
        write_inputs(args.output / "inputs", args.owner),
        write_gallery(args.output / "gallery", args.owner, args.gallery_workers),
        write_run(args.output / args.slug, args.owner, args.slug, query_limit=args.query_limit,
                  resume_from=args.resume_from, rerank_batch_size=args.rerank_batch_size,
                  query_batch_size=args.query_batch_size, config=args.config, adapter_from=args.adapter_from,
                  adapter_dataset=args.adapter_dataset, part=args.part),
    ]
    for folder in folders:
        print(folder)


if __name__ == "__main__":
    main()
