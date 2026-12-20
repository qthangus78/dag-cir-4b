"""Prepare only the verified MERIT holdout and the frozen BCE evaluation notebook."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from build_cirr_merit_compare import SETUP
from build_pinpoint_shared_qwen import ACCELERATOR, COMPETITION, OWNER, write_notebook
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT

WORKDIR = ROOT / "outputs/merit_holdout"
DATA = ROOT / "data/merit_holdout"
SLUG = "cs419-merit-holdout-bce"
DATA_SLUG = "cs419-merit-holdout-80"


def prepare() -> dict:
    from scripts.import_merit_cir import HOLDOUT, read_rows, pixel_hash
    from src.data.schemas import DatasetSplitGuard

    source = DATA / "queries-test.json"
    if sha256(source.read_bytes()).hexdigest() != "826fc143f318e0b15847361c0a2a612680d89ba546cd5da0bd373db3a6c529b8":
        raise ValueError("Release mismatch")
    groups = read_rows(source, "test")
    expected = [q.manifest() for category, count in HOLDOUT.items() for q in groups[category][:count]]
    rows = json.loads((DATA / "test_queries.json").read_text(encoding="utf-8"))
    images = json.loads((DATA / "test_images.json").read_text(encoding="utf-8"))
    gallery = json.loads((DATA / "test_gallery.json").read_text(encoding="utf-8"))
    if len(rows) != 80 or len(set(gallery)) != 284 or len(images) != 445:
        raise ValueError("Incomplete MERIT holdout")
    for row, original in zip(rows, expected, strict=True):
        if any(row[k] != value for k, value in json.loads(json.dumps(original)).items()):
            raise ValueError("Released MERIT query changed")
    pixels = json.loads((WORKDIR / "train_pixels.json").read_text(encoding="utf-8"))
    overlap = set(pixels.values()) & {item["pixel_sha256"] for item in images.values()}
    excluded = sorted(k for k, item in images.items() if item["pixel_sha256"] in overlap)
    if len(pixels) != 10898 or len(excluded) != 2 or {k.removeprefix("merit:") for k in pixels} & images.keys():
        raise ValueError(f"Holdout overlap or missing train manifest: {len(overlap)} pixels")
    query_ids = {q["query_id"] for q in rows}
    hashes = {}
    for percent in (0, 10, 20):
        name = f"bce_mix_{percent}"
        folder = ROOT / "outputs/bce_mix/train" / name
        split = json.loads((folder / "split.json").read_text(encoding="utf-8"))
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        train = run["config"]["training"]
        if (query_ids.intersection(split["train"] + split["dev"]) or train["loss"] != "bce"
                or train["cirr_percent"] != percent or len(run["history"]) != 3
                or run["model_mode"]["fallback_mode"] or run["mode"] != "train"):
            raise ValueError(f"Incorrect training run: {name}")
        hashes[name] = run["adapter_sha256"]
        for file, digest in hashes[name].items():
            if sha256((folder / "adapter" / file).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Incorrect adapter: {name}")
    DatasetSplitGuard.register_eval_only(DATA, list(images) + ["merit:" + k for k in images])
    dest = WORKDIR / "dataset"
    dest.mkdir(parents=True, exist_ok=True)
    blob = dest / "merit_holdout.bin"
    with ZipFile(blob, "w") as archive:
        for name in ("test_queries.json", "test_gallery.json", "test_images.json"):
            archive.write(DATA / name, name)
        files = {item["path"]: item["pixel_sha256"] for item in images.values()}
        for name, digest in sorted(files.items()):
            path = (DATA / name).resolve()
            if not path.is_relative_to((DATA / "images/test").resolve()) or pixel_hash(path.read_bytes())[0] != digest:
                raise ValueError(f"Image mismatch: {name}")
            archive.write(path, name)
    (dest / "dataset-metadata.json").write_text(json.dumps(dict(
        title="CS419 MERIT Holdout 80", id=f"{OWNER}/{DATA_SLUG}", licenses=[{"name": "Apache 2.0"}])))
    return dict(overlap_ids=excluded, adapters=hashes, holdout_sha256=sha256(blob.read_bytes()).hexdigest())


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    params = prepare()
    payload, digest = source_bundle(tuple(ROOT / name for name in (
        "kaggle/merit_holdout.py", "src/training/__init__.py", "src/training/merit_lora.py")))
    run = f"params = {params!r}\n" + """params.update(commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA)
os.environ['PYTHONPATH'] = os.pathsep.join([str(CODE), str(libs), os.environ.get('PYTHONPATH', '')])
subprocess.run([sys.executable, '-u', str(CODE / 'kaggle/merit_holdout.py'), json.dumps(params)], check=True)
"""
    write_notebook(WORKDIR / SLUG, OWNER, SLUG, "CS419 MERIT Holdout BCE", [
        ("code", "setup", SETUP), ("code", "source", bootstrap(payload, digest)), ("code", "run", run),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
        competition_sources=[COMPETITION], dataset_sources=[f"{OWNER}/{DATA_SLUG}"],
        kernel_sources=[f"{OWNER}/cs419-{name}" for name in (
            "shared-qwen-inputs", "merit-offline-inputs", "bce-cirr-mix")])
    print(digest, params)


if __name__ == "__main__":
    main()
