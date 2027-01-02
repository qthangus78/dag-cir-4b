"""Build the private offline notebook of the WeMM query LoRA with a second search round. Uploads nothing.

    python kaggle/build_wemm_lora.py
    python kaggle/build_wemm_lora.py --v2c --bao   # V11-C pack, rewritten sentences, layout D, both strengths scored by V10
    python kaggle/build_wemm_lora.py --v2d --bao   # V2-C inputs and 4,000 more CIRR queries for a keep term, two keep weights, strength 0.5
    python kaggle/build_wemm_lora.py --v2c-pinpoint   # the 1,000 PinPoint queries with the finished V2-C run, no training
    python kaggle/build_wemm_lora.py --v2c-pinpoint --strength 0.5   # report only: the lock stays at strength 1.0

It reads the V11-B train pack and the V11 validation pack (kaggle/build_v11_pack.py), and writes two small new datasets:
the stored WeMM lists and V10 scores of PinPoint without any label, and the released train sentences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_shared_qwen import GALLERY_SLUG
from build_reranker_lora import INPUTS as BAO_QWEN, OWNER as BAO, ENV, PEFT, PEFT_SHA, SETTINGS, bootstrap, offline_install, source_bundle
from build_reranker_lora_v10 import SLUG as V10_SLUG, SUPPLEMENT_SLUG, WARM, replace, verify_notebook
from build_reranker_lora_v11 import LOCATE as V11_LOCATE, RUNNER as V11_RUNNER
from build_shared_qwen_benchmark import ACCELERATOR, INPUT_SLUG, OWNER, write_notebook
from build_v11_pack import EVAL_SLUG, TRAIN_SLUG, WORK as PACKS
from build_wemm_lasco import INPUTS as LASCO_INPUTS
from build_wemm_trial import INPUTS as WEMM_INPUTS
from cir_notebook import DOCKER_IMAGE
from lora_data import Guard, Row, read, save, sha
from lora_v10_plan import TRAIN
from wemm_lora_plan import released_text, settings, total_parameters
from src.data.cir_train import load_queries

SLUG, LISTS_SLUG, TEXTS_SLUG = "cs419-wemm-query-lora", "cs419-wemm-pinpoint-lists", "cs419-wemm-lora-texts"
WORK, RUNS = ROOT / "outputs/wemm_lora", ROOT / "outputs/kaggle_runs"
LISTS, TEXTS = "wemm_lists.bin", "wemm_train_texts.json"   # .bin keeps Kaggle from unpacking the archive
MODULES = ("query_update", "wemm_lora_plan", "wemm_lora_v2b", "wemm_lora_train", "wemm_lora_eval", "lora_v11_plan", "lora_v11_train", "v11_eval",
           "lora_v10_plan", "lora_v10_train", "lora_train", "lora_eval", "lora_data", "lora_vision", "embed_lora", "embed_lora_plan",
           "embed_lora_pinpoint", "wemm_trial", "wemm_data", "vocab_prune")
CONFIG_NAMES = ("wemm_lora.yaml", "wemm_v10.yaml", "reranker_lora_v11.yaml", "shared_qwen_lora_v10_d100.yaml")
V2_CONFIGS = (*CONFIG_NAMES, "wemm_lora_v2d.yaml", "reranker_lora_v11c.yaml")
NEEDED = ("manifest", "base", "round1", "supplement", "own", "lasco", "coco", "wemm", "train_pack", "eval_pack", "mirror", "lists", "texts", "v10")

LOCATE = replace(
    V11_LOCATE,
    ('"v11_eval.bin": "eval_pack"}', f'"v11_eval.bin": "eval_pack", {LISTS!r}: "lists", {TEXTS!r}: "texts"}}'),
    ('    if "images_0.zip" in files:',
     '    if here.name == "epoch_1" and here.parent.name == "cir_reranker_v10" and "adapter_model.safetensors" in files:\n'
     '        FOUND["v10"].append(here)\n    if "images_0.zip" in files:'))
# Bao's account holds copies with only the photos that both first V11 packs name. The V11-B pack carries the newer photos itself.
BAO_DATASETS = ("cs419-wemm-v2b-train", "cs419-wemm-v2b-eval", "cs419-wemm-v2b-teacher-photos", "cs419-wemm-v2b-photos",
                "cs419-wemm-v2b-lasco", "cs419-wemm-v2b-model")
BAO_FILES = {
    "round1": ("embed_teacher_input.bin", "485cbecd8a814af11256e62d5ca5b9901fb4b5bebd767a6de59af05f5fd67e18"),
    "supplement": ("fashioniq-addition.bin", "7c577a3f82b0be9ab704b6b87ca42c3184ef0ea13fee35ac8c6574b5903a912c"),
    "own": ("embed_lora_input.bin", "3d5d8ec3382ff672f06da0bb7ccbe257e239687da04d8de1380d46aebacf0b08"),
    "photos": ("v2b_photos.bin", "89f65f0fc68a30080585422a9b0559afe53e11dbaab08ae9c74bdf711648a42c"),
    "coco": ("v2b_coco.bin", "263f92968919baf17dba4e82fbdf4719cfb54fa3da26b36c4668388e97a68bee"),
    "lasco": ("v2b_lasco.bin", "a81147f0fb7245c5ca91ff4ec9a39881e1cb62cffb334bfe2cee138fb29fcd2a"),
    "model": ("wemm_v2b.bin", "ddb8b13d3e57a7c5cb829785600b587ff97f6365e2bf10c0f62a88189de59f08"),
    "train_pack": ("v11_train.bin", "0a87c7dee63a0fb78029758a26e0dfba34bce7eb8457e42d825f4da49d488db3"),
    "eval_pack": ("v11_eval.bin", "cad00b8616fea650454fcafa6e471102d1cce8fa9cfd300b1cf21ceb19971fec"),
    "lists": (LISTS, "87fa7368ee6a7fa0c97e9c4810a471356bab3370ded60a92ce70e88b84d0813c"),
    "texts": (TEXTS, "57d1993894d645f057bd00dd1420959d5abd4e5947970051faeb3a8600182a92"),
}
# V2-C replaces the train inputs and adds the V10 scores that the V2-B run stored on validation.
SCORES, V2B_RUN = "v2c_val_scores.jsonl", ROOT / "artifacts/kaggle/cs419-wemm-query-lora-v2b/run-v2/wemm_lora_v2b"
V2C_TRAIN, V2C_SCORES = "cs419-wemm-v2c-train", "cs419-wemm-v2c-val-scores"
# The V2-C run checked these digests on Bao's account. V2-D and the reranker V12-D read the same files, so nothing is uploaded again.
V2C_FILES = {"train_pack": ("v11_train.bin", "36ae1c0f169dbe5f78b52c553011a6cf469128c82958ea08c3362bcb60365e6a"),
             "texts": (TEXTS, "eb9e485f45b110919668097194ea7b847e1a1f4e30b2f87abdd3d2d5d900aa53"),
             "scores": (SCORES, "0608e4ece4d196a3cbfa0a5ce9778f928bc584ea73a36f5a9af8215bf0f0be71")}
# V2-D adds one small file: CIRR train queries that no pack teaches. Their photos are already in the packs.
KEEP, V2D_KEEP = "v2d_keep.json", "cs419-wemm-v2d-keep"
BAO_LOCATE = """
from zipfile import ZipFile
MARKS = {name: key for key, (name, _) in FILES.items()} | {"adapter_model.safetensors": "v10", "images_0.zip": "mirror"}
FOUND = {name: [] for name in (*MARKS.values(), "manifest")}
for folder, _, files in os.walk(INPUT):
    here = Path(folder)
    if here.name == "shared_qwen_inputs" and "manifest.json" in files:
        FOUND["manifest"].append(here / "manifest.json")
    for name in set(files) & MARKS.keys():
        FOUND[MARKS[name]].append(here / name)
if any(len(paths) != 1 for paths in FOUND.values()):
    raise ValueError(f"Expected one copy of every input: {FOUND}")
FOUND = {name: path for name, (path,) in FOUND.items()}
for key, (name, expected) in FILES.items():
    if digest(FOUND[key]) != expected:
        raise ValueError(f"Changed input: {name}")
for key, folder in (("photos", WORK / "photos"), ("model", WORK / "model")):
    with ZipFile(FOUND[key]) as archive:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in archive.namelist()):
            raise ValueError(f"Unsafe path in {key}")
        archive.extractall(folder)
FOUND |= {"base": WORK / "photos", "wemm": WORK / "model/wemm_inputs", "v10": FOUND["v10"].parent, "mirror": FOUND["mirror"].parent.parent}
PLACES = {name: str(FOUND[name]) for name in NEEDED}
FOUND["manifest"] = [FOUND["manifest"]]   # the install cell unpacks one match
print("Inputs located", round(time.monotonic() - STARTED), "s", flush=True)
"""
STAGES = """
EVAL = "from wemm_lora_eval import main; import sys; main(sys.argv[1], sys.argv[2])"
SCRATCH, TRAINED = WORK / "eval", OUTPUT_DIR / "lora"

def evaluate(name, names, packs, **more):
    arguments = dict(folders={k: PLACES[k] for k in names}, packs={k: PACKS[k] for k in packs}, trained=str(TRAINED),
                     scratch=str(SCRATCH), out=str(OUTPUT_DIR), start=STARTED, variant=VARIANT, **more)
    return stage(name, EVAL, name, json.dumps(arguments), minutes=KILL[name])
"""
TRAINING = """
provenance = dict(variant=VARIANT, commit=GIT_COMMIT, dirty=GIT_DIRTY, source_sha256=SOURCE_SHA, train_pack_sha256=PACKS["train"][1],
                  texts_sha256=PACKS["texts"][1], offline_sha256=OFFLINE_SHA, native_bf16=bf16)
# The training process receives train inputs only: no validation pack, no PinPoint path (DR-02).
TRAIN_CODE = ("from wemm_lora_train import run; from pathlib import Path as P; import json,sys; a=sys.argv; "
              "run({k: P(v) for k, v in json.loads(a[1]).items()}, P(a[2]), P(a[3]), P(a[4]), P(a[5]), float(a[6]), json.loads(a[7]))")
PHOTOS = ("base", "coco", "lasco")
if evaluate("precheck", (*PHOTOS, "wemm", "mirror", "v10"), ("eval", "train", "lists", "texts")):
    if evaluate("encode", (*PHOTOS, "wemm"), ("eval",)):
        reranked = evaluate("rerank", (*PHOTOS, "v10"), ("eval",))
        places = {k: PLACES[k] for k in ("base", "round1", "supplement", "own", "lasco", "wemm")}
        trained_ok = stage("train", TRAIN_CODE, json.dumps(places), PACKS["train"][0], PACKS["texts"][0], TRAINED, WORK / "train",
                           STARTED, json.dumps(provenance), minutes=KILL["train"])
        shutil.rmtree(WORK / "train", ignore_errors=True)
        compared = ((trained_ok and reranked) or VARIANT == "v1") and evaluate("compare", (*PHOTOS, "wemm", "v10"), ("eval",))
        locked = (compared or VARIANT == "v1") and evaluate("lock", (), ())
        # Four input layouts for queries with several photos. A report after the lock: a failure here stops nothing.
        evaluate("wording", (*PHOTOS, "wemm"), ("eval",))
        shutil.rmtree(SCRATCH, ignore_errors=True)
        # wemm_lora_eval refuses to rank PinPoint before lock.json names one setting. The precheck only compares query IDs.
        if locked:
            evaluate("pinpoint", ("wemm", "mirror", "v10"), ("lists",))
"""


KNOWN = """
known = OUTPUT_DIR / "scores_known"
known.mkdir(parents=True, exist_ok=True)
shutil.copyfile(PLACES["scores"], known / "p_yes_new.jsonl")   # checked by the locate cell, compared with fresh scores before use
"""


# The first V2-C run stopped at its lock step. This part repeats the lock from its stored validation scores, then ranks the sample.
PINPOINT = """
for name, expected in RUN_FILES.items():
    source, target = Path(PLACES["run"]) / name, OUTPUT_DIR / name
    if digest(source) != expected:
        raise ValueError(f"Changed run file: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
if evaluate("lock", (), ()):
    lock = json.loads((OUTPUT_DIR / "lock.json").read_text())
    if {k: lock[k] for k in LOCKED} != LOCKED:
        raise ValueError(f"Another setting was locked: {lock}")
    evaluate("pinpoint", ("wemm", "mirror", "v10"), ("lists",), sample_only=True)
"""

SAMPLE_ONLY = replace(TRAINING, ('evaluate("pinpoint", ("wemm", "mirror", "v10"), ("lists",))',
                                 'evaluate("pinpoint", ("wemm", "mirror", "v10"), ("lists",), sample_only=True)'))

V2D_STAGES = replace(SAMPLE_ONLY, ('"lasco", "wemm")}', '"lasco", "wemm", "keep")}'),
                     ('texts_sha256=PACKS["texts"][1],', 'texts_sha256=PACKS["texts"][1], keep_sha256=FILES["keep"][1],'))

REPORT = replace(PINPOINT, (', sample_only=True)', ', sample_only=True, adapter=ADAPTER, known=(PLACES["known"], KNOWN_SHA))'))


def runner(variant: str = "v1", stages: str = "") -> str:
    """The V11 process runner, with the stages of this notebook."""
    head, rest = V11_RUNNER.split("EVAL = ")
    return f"VARIANT = {variant!r}\n" + head + rest[rest.index("def stage("):rest.index("def evaluate(")] + (KNOWN if variant in ("v2c", "v2d") and not stages else "") + STAGES + (stages or (V2D_STAGES if variant == "v2d" else TRAINING))


def pinpoint_lists() -> dict[str, Any]:
    """WeMM lists and V10 scores of the finished PinPoint run. They hold no label."""
    ids = read(RUNS / "wemm_pinpoint_1000/wemm_pinpoint/gallery_ids.json")
    parts = []
    for n in (1, 2):
        run = read(RUNS / f"wemm_pinpoint_full/part{n}/run.json")
        if run["labels_scored"] or run["depth"] != 100 or run["gallery"] != len(ids):
            raise ValueError("Unexpected PinPoint run")
        parts.append(np.load(RUNS / f"wemm_pinpoint_full/part{n}/wemm_lists.npz"))
    joined = {name: np.concatenate([p[name] for p in parts]) for name in ("query_ids", "candidates", "p_yes")}
    if len(set(joined["query_ids"].tolist())) != 7635 or joined["candidates"].max() >= len(ids) or not np.isfinite(joined["p_yes"]).all():
        raise ValueError("Incomplete PinPoint lists")
    # The first 1,000 queries were also stored with photo names, which proves the order of the gallery IDs.
    place = {q: n for n, q in enumerate(joined["query_ids"].tolist())}
    with (RUNS / "wemm_pinpoint_1000/wemm_pinpoint/wemm_stage1.jsonl").open(encoding="utf-8") as stream:
        sample = [json.loads(line) for line in stream]
    shares = [len({ids[k] for k in joined["candidates"][place[r["query_id"]]]} & set(r["candidate_ids"])) / 100 for r in sample]
    if np.mean(shares) < 0.98:
        raise ValueError("The gallery order does not match the stored lists")
    return joined | {"gallery_ids": np.array(ids), "sample_ids": np.array([r["query_id"] for r in sample])}


def train_texts(pack: Path, rewritten: bool = False) -> dict[str, list[Any]]:
    """[sentence, whether the pack holds a rewritten one] for the train queries whose pack text differs from its source.

    With `rewritten`, every query keeps the sentence that the 8B scored, and only the [REF1] markers come back.
    """
    for source in (pack, ROOT / "data/external_cir/embed_v1/rewrites.json", ROOT / "data/cir/train"):
        Guard.assert_trainable("WeMM train texts", source)
    with ZipFile(pack) as archive:
        data = json.loads(archive.read("manifest.json"))
    Guard.assert_no_eval_overlap("WeMM train texts", data["files"])
    released = read(ROOT / "data/external_cir/embed_v1/rewrites.json")["queries"]
    queries = {q["query_id"]: q for q in load_queries()}
    found = {}
    for row in data["epoch"] + data["probe"]:
        i = row["query_id"]
        if not rewritten and queries.get(i, {}).get("origin") == "embed_v1":
            found[i] = [released_text(released[i]["source_text"]), True]
        elif row["source"] == "MERIT":
            found[i] = [queries[i]["modification_text"], False]
    return found


def keep_queries(pack: Path) -> list[Row]:
    """CIRR train queries for the keep term, each with its own photo. No label, target or score leaves the train file."""
    import random

    import wemm_lora_v2b as variant

    for source in (pack, ROOT / "data/cir/train"):
        Guard.assert_trainable("WeMM keep queries", source)
    with ZipFile(pack) as archive:
        data = json.loads(archive.read("manifest.json"))
    cfg, taught = variant.settings("v2d"), data["epoch"] + data["probe"]
    names, photos = {r["query_id"] for r in taught}, {i for r in taught for i in r["reference_ids"]}
    found = sorted((q for q in load_queries() if q["source"] == cfg["keep"]["source"] and q["train_eligible"] and q["query_id"] not in names
                    and len(q["reference_ids"]) == 1 and q["reference_ids"][0] in data["files"]), key=lambda q: q["query_id"])
    random.Random(settings()["seed"]).shuffle(found)
    chosen = []
    for q in found:
        if len(chosen) < cfg["keep"]["queries"] and q["reference_ids"][0] not in photos:
            photos.add(q["reference_ids"][0])
            chosen.append(dict(query_id=q["query_id"], source=q["source"], reference_ids=q["reference_ids"], text=q["modification_text"]))
    return variant.check_kept(chosen, data, cfg["keep"])


def dataset(folder: Path, slug: str, title: str, note: str, owner: str = OWNER) -> None:
    save(folder / "dataset-metadata.json", dict(id=f"{owner}/{slug}", title=title, licenses=[{"name": "other"}], description=note))


def preflight(name: str, pack: Path, digest: str, texts: dict[str, list[Any]]) -> Row:
    """Check every query, image ID, teacher logit and label weight before writing a GPU notebook."""
    import torch
    import wemm_lora_v2b as variant
    from lora_v11_plan import settings as v11_settings
    from lora_v11_train import load_pack

    data = load_pack(pack, digest, v11_settings(variant.VARIANTS[name]))
    rows, probe, coverage = variant.prepare_data(data, texts, variant.settings(name))
    place = {i: n for n, i in enumerate(sorted(data["files"]))}
    paths = {i: i for i in place}
    for row in rows + probe:
        teacher = [v for _, v in row["listwise"]]
        sample = variant.make_sample(row, place, paths, 1.0)
        if (sample.listed.tolist() != [place[i] for i, _ in row["listwise"]]
                or not torch.equal(sample.teacher, torch.tensor(teacher, dtype=torch.float32))
                or sample.labelled.tolist() != [place[i] for i, _ in row["positives"] + row["negatives"]]
                or not torch.equal(sample.weights, torch.tensor([v for _, v in row["positives"] + row["negatives"]], dtype=torch.float32))):
            raise ValueError(f"Changed scores or labels for {sample.query_id}")
    return coverage


def known_scores(path: Path) -> int:
    """V10 scores of the finished V2-B run on validation, one line per pair. The base run and the LoRA run never overlap."""
    seen: dict[tuple[str, str], str] = {}
    for part in ("scores", "scores_lora"):
        for line in (V2B_RUN / part / "p_yes_new.jsonl").read_text(encoding="utf-8").splitlines():
            query, photo, _ = json.loads(line)
            if (query, photo) in seen:
                raise ValueError(f"Pair scored twice: {query}")
            seen[query, photo] = line
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(seen.values()) + "\n", encoding="utf-8", newline="\n")
    return len(seen)


def build(variant: str = "v1", bao: bool = False) -> Row:
    if bao != (variant in ("v2c", "v2d")) and variant != "v2b":
        raise ValueError("Bao's account only holds the V2-B and V2-C inputs, and V2-C and V2-D only run there")
    full, v2c, v2d = variant != "v1", variant in ("v2c", "v2d"), variant == "v2d"   # V2-D reads the V2-C inputs
    work = WORK.with_name(f"wemm_lora_{variant}") if full else WORK
    slug = f"{SLUG}-{variant}" if full else SLUG
    root = PACKS.with_name("reranker_lora_v11c") if v2c else PACKS
    if not full and (work / slug).exists():
        raise FileExistsError("V1 has finished and used the older pack. Its notebook is not rebuilt.")
    title = "CS419 WeMM Query LoRA" + ({"v1": "", "v2b": " V2-B", "v2c": " V2-C", "v2d": " V2D"}[variant])
    parameters = total_parameters("lora", settings())
    packs = read(root / "packs.json")
    if any(sha(ROOT / packs[name]["path"].replace("\\", "/")) != packs[name]["sha256"] for name in ("train", "eval")) or sha(PEFT) != PEFT_SHA:
        raise ValueError("Changed local inputs")
    train_file = ROOT / packs["train"]["path"].replace("\\", "/")
    sentences = train_texts(train_file, rewritten=v2c)
    coverage = preflight(variant, train_file, packs["train"]["sha256"], sentences) if full else {}
    inputs = WORK.with_name("wemm_lora_v2c") if v2d else work
    lists, texts = inputs / "lists" / LISTS, inputs / "texts" / TEXTS
    if v2d:
        if read(texts) != sentences:
            raise ValueError("The train sentences changed since V2-C")
    else:
        for path in (lists, texts):
            path.parent.mkdir(parents=True, exist_ok=True)
        with lists.open("wb") as stream:
            np.savez_compressed(stream, **pinpoint_lists())
        dataset(lists.parent, LISTS_SLUG, "CS419 WeMM PinPoint Lists", "Private evaluation only. Never used for training. No labels.")
        save(texts, sentences)
        dataset(texts.parent, TEXTS_SLUG, "CS419 WeMM LoRA Texts", "Private academic train sentences as released. Original terms apply.")
    digests = {"train": packs["train"]["sha256"], "eval": packs["eval"]["sha256"], "lists": sha(lists), "texts": sha(texts)}

    files, datasets, scored = dict(BAO_FILES), BAO_DATASETS, 0
    if v2c:   # the two small photo packs move into the new train dataset unchanged
        scores = inputs / "scores" / SCORES
        scored = sum(1 for _ in scores.open(encoding="utf-8")) if v2d else known_scores(scores)
        found = {"train_pack": ("v11_train.bin", digests["train"]), "texts": (TEXTS, digests["texts"]), "scores": (SCORES, sha(scores))}
        if v2d and found != V2C_FILES:
            raise ValueError("The local inputs differ from the V2-C copies on Bao's account")
        files |= found
        datasets = (V2C_TRAIN, V2C_SCORES, *BAO_DATASETS[1:])
    kept = 0
    if v2d:
        path, rows = work / "keep" / KEEP, keep_queries(train_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, rows)
        dataset(path.parent, V2D_KEEP, "CS419 WeMM V2D Keep", "Private academic CIRR train queries without labels. Original terms apply.", BAO)
        files["keep"], datasets, kept = (KEEP, sha(path)), (*datasets, V2D_KEEP), len(rows)
    if bao and any(files[key][1] != digests[name] for key, name in (("train_pack", "train"), ("eval_pack", "eval"), ("lists", "lists"), ("texts", "texts"))):
        raise ValueError("Bao's copies are older than the local packs")

    code = ROOT / "kaggle"
    names = V2_CONFIGS if v2c else (*CONFIG_NAMES, "wemm_lora_v2b.yaml") if full else CONFIG_NAMES
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in names), *(code / f"{n}.py" for n in MODULES)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{work.name}"), ("/temp/cir_reranker", f"/temp/{work.name}"))
    install = replace(offline_install(),
                      ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    named = {"train": "train_pack", "eval": "eval_pack", "lists": "lists", "texts": "texts"}
    folder = work / ("bao_notebook" if bao else slug)
    needed = (*NEEDED, *(("scores",) if v2c else ()), *(("keep",) if v2d else ()))
    locate = f"FILES = {files!r}\n" + BAO_LOCATE if bao else LOCATE
    if bao:
        env = replace(env, ("free < 8*2**30", "free < 30*2**30"))   # two archives are unpacked first
        owner, kernels = BAO, (BAO_QWEN, GALLERY_SLUG)
    else:
        owner, kernels = OWNER, (INPUT_SLUG, WEMM_INPUTS, LASCO_INPUTS, GALLERY_SLUG, V10_SLUG)
        datasets = ("cs419-cir-train-val-v4", "cs419-embed-teacher-input", SUPPLEMENT_SLUG, "cs419-embed-lora-input", TRAIN_SLUG, EVAL_SLUG,
                    LISTS_SLUG, TEXTS_SLUG)
    description = {"v1": "", "v2b": "V2-B uses the repaired V11-B lists and labels, with weighted sigmoid BCE on labelled pairs and a light InfoNCE. ",
                   "v2c": "V2-C keeps the loss of V2-B. It adds the CIRR queries that the 32B judged, reads the sentences that the 8B scored, "
                          "names every reference photo, and lets V10 score the LoRA at strengths 0.5 and 1.0. ",
                   "v2d": "V2-D teaches the labelled queries of V2-C with the same loss for one epoch. 4,000 other CIRR queries without labels only keep "
                          "their vector near the one of the original WeMM. Two keep weights are trained and validation picks one, "
                          "at strength 0.5 unless 1.0 is better beyond noise. "}[variant]
    write_notebook(folder, slug, title, [
        ("markdown", "purpose", f"# {title} and a second search round\n{description}Both are measured on the 1,403 validation queries with the "
                                "frozen V10. One setting is locked before a separate process ranks PinPoint. No PinPoint label is read."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"TRAIN = {TRAIN!r}\nNEEDED = {needed!r}\n" + locate),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", f"DIGESTS = {digests!r}\nKILL = {settings()['kill_minutes']!r}\n"
                        f"PACKS = {{k: (PLACES[place], DIGESTS[k]) for k, place in {named!r}.items()}}\n" + runner(variant)),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"],
       id=f"{owner}/{slug}", dataset_sources=[f"{owner}/{d}" for d in datasets], kernel_sources=[f"{owner}/{k}" for k in kernels])
    verify_notebook(folder, slug, fingerprint, owner)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, digests=digests, texts=len(sentences),
                  account=owner, variant=variant, known_val_scores=scored, keep_queries=kept, coverage=coverage, parameters=parameters, valid_for_submission=False,
                  rewritten=sum(flag for _, flag in sentences.values()), notebook_kb=round((folder / f"{slug}.ipynb").stat().st_size / 1e3),
                  lists_mb=round(lists.stat().st_size / 1e6, 1))
    save(work / ("build_bao.json" if bao else "build.json"), report)
    return report


V2C_RUN, V2C_KERNEL = ROOT / "artifacts/kaggle/cs419-wemm-query-lora-v2c/run-v1", "cs419-wemm-query-lora-v2-c"


V2C_PINPOINT = ROOT / "artifacts/kaggle/cs419-wemm-v2c-pinpoint/run-v1"


def build_pinpoint(strength: float | None = None) -> Row:
    """The fixed 1,000 PinPoint queries for the setting that validation locked. It reads the output of the finished V2-C notebook.

    With `strength`, it reports the same adapter at that strength, and reuses the V10 scores of the first PinPoint run.
    """
    work, slug, title = WORK.with_name("wemm_lora_v2c_pinpoint"), "cs419-wemm-v2c-pinpoint", "CS419 WeMM V2C PinPoint"
    first = slug
    if strength is not None:
        tag = f"s{round(strength * 100):03d}"
        work, slug, title = work.with_name(f"{work.name}_{tag}"), f"{slug}-{tag}", f"{title} {tag.upper()}"
    local = read(V2C_RUN / "metrics_local.json")   # written after the validation scores were recomputed
    prefix, wanted = "wemm_lora_v2c/", ("points/", "val_", "update.json", "lora_choice.json", "lora/summary.json", "lora/final/")
    run_files = {name: value for path, value in local["files_sha256"].items()
                 if (name := path.removeprefix(prefix)).startswith(wanted) and not name.endswith("_lora.npy") and not name.startswith("val_queries")}
    if any(sha(V2C_RUN / prefix / name) != value for name, value in run_files.items()):
        raise ValueError("The downloaded V2-C run changed")
    locked = {k: local["lock_local"][k] for k in ("chosen", "adapter", "adapter_sha256", "queries")}
    files, needed = {k: BAO_FILES[k] for k in ("model", "lists")}, ("manifest", "wemm", "mirror", "lists", "v10", "run")
    locate = replace(BAO_LOCATE,
                     ('"manifest")}\n', '"manifest", "run")}\n'),
                     ('    here = Path(folder)\n', '    here = Path(folder)\n    if "wemm_lora_v2c" in here.parts:   # its adapters are not V10\n'
                      '        if here.name == "wemm_lora_v2c":\n            FOUND["run"].append(here)\n        continue\n'),
                     ('for key, folder in (("photos", WORK / "photos"), ("model", WORK / "model")):', 'for key, folder in (("model", WORK / "model"),):'))
    extra, stages, note = "", PINPOINT, "ranks the fixed 1,000 PinPoint queries. "
    if strength is not None:
        adapter = f"{locked['adapter'].split('@')[0]}@{strength:g}"
        if adapter == locked["adapter"] or adapter not in read(V2C_RUN / prefix / "lora_choice.json")["after_v10"]:
            raise ValueError(f"Not another strength measured on validation: {adapter}")
        scores = "wemm_lora_v2c_pinpoint/pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl"
        expected = read(V2C_PINPOINT / "metrics_local.json")["files_sha256"][scores]
        if sha(V2C_PINPOINT / scores) != expected:
            raise ValueError("The downloaded PinPoint run changed")
        needed, stages = (*needed, "known"), REPORT
        extra = f"ADAPTER, KNOWN_SHA = {adapter!r}, {expected!r}\n"
        note = f"ranks the fixed 1,000 PinPoint queries with the same LoRA at strength {strength:g}, as a report only. The lock stays at {locked['adapter']}. "
        locate = replace(locate, ('"manifest", "run")}\n', '"manifest", "run", "known")}\n'),
                         ('    here = Path(folder)\n', '    here = Path(folder)\n    if "wemm_lora_v2c_pinpoint" in here.parts:   # only its V10 scores are read\n'
                          '        if "p_yes_pinpoint.jsonl" in files:\n            FOUND["known"].append(here / "p_yes_pinpoint.jsonl")\n        continue\n'))
    code = ROOT / "kaggle"
    bundle, fingerprint = source_bundle((*(ROOT / "configs" / n for n in V2_CONFIGS), *(code / f"{n}.py" for n in MODULES)))
    env = replace(ENV.split("offline, =")[0], ("/working/cir_reranker", f"/working/{work.name}"), ("/temp/cir_reranker", f"/temp/{work.name}"),
                  ("free < 8*2**30", "free < 30*2**30"))
    install = replace(offline_install(), ('manifest, = INPUT.rglob("shared_qwen_inputs/manifest.json")', 'manifest, = FOUND["manifest"]'),
                      ("wheel = WORK / WHEEL", WARM.strip() + "\nwheel = WORK / WHEEL"))
    folder = work / "bao_notebook"
    write_notebook(folder, slug, title, [
        ("markdown", "purpose", f"# {title}\nThe LoRA of V2-C was trained and chosen on the 1,403 validation queries. This notebook repeats that lock "
                                f"from the stored scores and {note}Nothing is trained or chosen here. "
                                "No PinPoint label is read."),
        ("code", "environment", SETTINGS + env),
        ("code", "locate", f"NEEDED = {needed!r}\nFILES = {files!r}\n" + locate),
        ("code", "packages", install),
        ("code", "source", bootstrap(bundle, fingerprint)),
        ("code", "run", extra + f"RUN_FILES = {run_files!r}\nLOCKED = {locked!r}\nKILL = {settings()['kill_minutes']!r}\n"
                        f"PACKS = {{'lists': (PLACES['lists'], {files['lists'][1]!r})}}\n" + runner("v2c", stages)),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
       competition_sources=["generalist-gaming-agent"], id=f"{BAO}/{slug}",
       dataset_sources=[f"{BAO}/{d}" for d in ("cs419-wemm-v2b-eval", "cs419-wemm-v2b-model")],
       kernel_sources=[f"{BAO}/{k}" for k in (BAO_QWEN, GALLERY_SLUG, V2C_KERNEL, *((first,) if strength is not None else ()))])
    verify_notebook(folder, slug, fingerprint, BAO)
    report = dict(folder=str(folder.relative_to(ROOT)), source_sha256=fingerprint, locked=locked, run_files=run_files, valid_for_submission=False)
    save(work / "build_bao.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2b", action="store_true", help="Rebuild the retired V2-B notebook after restoring its original YAML.")
    parser.add_argument("--bao", action="store_true", help="Build the V2-B notebook for Bao's Kaggle account and its own input copies.")
    parser.add_argument("--v2c", action="store_true", help="Build V2-C. It needs --bao.")
    parser.add_argument("--v2d", action="store_true", help="Build V2-D on the inputs of V2-C. It needs --bao.")
    parser.add_argument("--v2c-pinpoint", action="store_true", help="Only the 1,000 PinPoint queries, with the finished V2-C run.")
    parser.add_argument("--strength", type=float, help="With --v2c-pinpoint: report this LoRA strength instead of the locked one.")
    options = parser.parse_args()
    if options.v2c_pinpoint:
        print(json.dumps(build_pinpoint(options.strength), indent=1))
        raise SystemExit
    print(json.dumps(build("v2d" if options.v2d else "v2c" if options.v2c else "v2b" if options.v2b else "v1", options.bao), indent=1))
