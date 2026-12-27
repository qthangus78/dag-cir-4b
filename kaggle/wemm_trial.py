"""GPU Kaggle run: does WeMM-Embedding-2B give the V10 reranker better photos than the current embedder?

encode: vectors of one query set (visual or circo) from one embedder (wemm or qwen)
pool:   the visual set, which is Visual 1212 plus the new CIRCO queries and the COCO photos that the current embedder ranks high
rerank: V10 scores the 100 best photos of both embedders, then Overall is compared query by query

WeMM and the reranker behind it run with the cut vocabulary that keeps the pipeline under 4B parameters. The current
pipeline runs unchanged. The COCO photos of the visual set are hard for the current embedder only, which favors WeMM. So a
pass there is checked again on all COCO photos (the circo set), and the rule needs both.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import numpy as np
import yaml

from embed_lora_plan import paired_gain
from lora_data import CONFIGS, Row, read, save
from src.models.backbones import l2_normalize
from src.models.shared_qwen import QwenEmbeddingBackbone, qwen_device_and_dtype
from vocab_prune import changed, prune_model
from wemm_data import ANNOTATIONS, MODEL, PHOTOS, SUMMARY, check_release

VAL, PIPELINE, TEMPLATE = "cir_split_1212_val", "shared_qwen_lora_v10_d100.yaml", "additional_chat_templates/sentence_transformers.jinja"
CURRENT, NEW, UNSEEN = "qwen", "wemm", ("i-CIR", "CIRCO", "LaSCo")
SIZES = {"earlier": (1212, 32334), "circo": (151, 123403)}


class WeMMBackbone(QwenEmbeddingBackbone):
    """WeMM-Embedding-2B behind the interface of the current embedder. The output head is dropped, embedding() never runs it."""

    def __init__(self, folder: Path, cfg: Row) -> None:
        from tokenizers import Tokenizer
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.model_name, self.license_name, self.revision = cfg["name"], cfg["license"], cfg["revision"]
        self.declared_params = cfg["parameters"]
        self.device, dtype = qwen_device_and_dtype(cfg["device"], cfg["dtype"])
        self.min_pixels, self.max_pixels, self.max_length = cfg["min_pixels"], cfg["max_pixels"], cfg["text_max_length"]
        self.image_loader_workers = cfg["image_loader_workers"]
        self.default_instruction, self.instruction = cfg["gallery_instruction"], next(iter(cfg["query_instructions"].values()))
        self.processor = AutoProcessor.from_pretrained(folder, padding_side="right")
        # AutoProcessor rebuilds the tokenizer as a plain Qwen3.5 one and loses the rules that WeMM was trained with.
        self.processor.tokenizer._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # This template of the release adds no generation prompt. The tokenizer itself appends the <embedding> token.
        self.processor.chat_template = (folder / TEMPLATE).read_text(encoding="utf-8")
        checkpoint, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            folder, dtype=dtype, attn_implementation="sdpa", output_loading_info=True)
        if any(loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Incomplete WeMM checkpoint: {loading}")
        self.torch_module = checkpoint.model.eval().to(self.device)

    def _messages(self, paths: list[str], text: str, instruction: str) -> list[Row]:
        """Photos, then the instruction and the sentence, all in one user turn as in the official evaluation."""
        photos = [{"type": "image", "image": str(Path(p).resolve()), "min_pixels": self.min_pixels, "max_pixels": self.max_pixels}
                  for p in paths]
        return [{"role": "user", "content": [*photos, {"type": "text", "text": f"{instruction} {text}".strip()}]}]


def parameters(module: Any) -> int:
    return sum(p.numel() for p in module.parameters())


def pipeline() -> Row:
    return yaml.safe_load((CONFIGS / PIPELINE).read_bytes())


def circo_set(rows: list[Row], trained: list[int], photos: Path, folder: Path, earlier: dict[str, str]) -> None:
    """The CIRCO validation queries that no LoRA has learned, with the text layout of the earlier CIRCO import.

    A photo that Visual 1212 already holds keeps that file, so its stored V10 scores stay valid.
    """
    def name(number: int) -> str:
        return f"coco2017:{number:012d}"

    corpus = [{"image_id": (i := f"coco2017:{p.stem}"), "image_path": earlier.get(i, str(p))} for p in sorted(photos.glob("*.jpg"))]
    queries = [{"query_id": f"circo:val:{r['id']}", "source": "CIRCO", "reference_ids": [name(r["reference_img_id"])],
                "modification_text": f"{r['shared_concept']} {r['relative_caption']}", "positive_ids": [name(i) for i in r["gt_img_ids"]]}
               for r in rows if r["id"] not in set(trained)]
    known = {c["image_id"] for c in corpus}
    if lost := {i for q in queries for i in (*q["reference_ids"], *q["positive_ids"])} - known:
        raise FileNotFoundError(f"{len(lost)} CIRCO photos are missing, first {sorted(lost)[:3]}")
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "corpus_val.json", corpus)
    save(folder / "queries_val.json", queries)


def stage_circo(earlier: Any, cfg: Row, staged: Path, folder: Path) -> None:
    """Unpack the COCO photos of the CPU notebook and write the CIRCO set on all of them."""
    paths = {c.image_id: c.image_path for c in earlier.corpus} | {i: p for q in earlier.queries for i, p in zip(q.reference_ids, q.reference_paths)}
    if (staged / PHOTOS).stat().st_size != read(staged / SUMMARY)["photos_bytes"]:
        raise ValueError("Incomplete COCO archive")
    with ZipFile(staged / PHOTOS) as archive:
        archive.extractall(folder / "photos")
    circo_set(read(staged / ANNOTATIONS), cfg["circo"]["trained"], folder / "photos", folder, paths)


def merged_set(earlier: Any, circo: Any, records: list[Any], folder: Path) -> Row:
    """Visual 1212 plus the new CIRCO queries. Labels and photos of Visual 1212 stay as they are.

    The gallery grows by the photos listed in the records, the correct photos of every CIRCO query and their references. These photos only join the gallery: a correct photo that an embedder misses stays missed.
    """
    corpus = [{"image_id": c.image_id, "image_path": c.image_path} for c in earlier.corpus]
    queries = [{**row, "reference_paths": q.reference_paths} for row, q in zip(read(Path(earlier.root_dir) / "queries_val.json"), earlier.queries, strict=True)]
    held, known = {c["image_id"] for c in corpus}, {q["query_id"] for q in queries}
    listed = {i for r in records for i in r.candidate_ids}
    wanted = listed | {i for q in circo.queries for i in (*q.reference_ids, *circo.qrels[q.query_id].positive_ids)}
    added = [{"image_id": c.image_id, "image_path": c.image_path} for c in circo.corpus if c.image_id in wanted - held]
    fresh = [q for q in read(Path(circo.root_dir) / "queries_val.json") if q["query_id"] not in known]
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "corpus_val.json", corpus + added)
    save(folder / "queries_val.json", queries + fresh)
    return {"queries": len(queries) + len(fresh), "gallery": len(corpus) + len(added), "new_queries": [q["query_id"] for q in fresh],
            "added_photos": [c["image_id"] for c in added], "added_only_as_label_or_reference": len(wanted - held - listed)}


def load_set(which: str, cfg: Row, inputs: dict[str, Path], scratch: Path) -> tuple[Any, dict[str, Any]]:
    """Queries, labels and photo paths, plus one record per query with the text that the reranker reads.

    earlier: Visual 1212. circo: 151 queries on all COCO photos. visual: both query sets merged, made by the pool stage.
    """
    from src.data.cirr_dataset import CIRRDataset
    from src.data.query_normalizer import QueryNormalizer
    from src.pipeline.stages import Stage1Record

    stored: dict[str, Any] = {}
    if which in ("earlier", "visual"):
        data = CIRRDataset(inputs["base"] / VAL if which == "earlier" else scratch / "visual", split="val", for_training=False)
        lines = (inputs["v10"] / "eval/visual_1212_stage1.jsonl").read_text(encoding="utf-8").splitlines()
        stored = {r.query_id: r for r in map(Stage1Record.from_json, lines)}
    else:
        folder = scratch / "circo"
        if not (folder / "queries_val.json").is_file():
            stage_circo(load_set("earlier", cfg, inputs, scratch)[0], cfg, inputs["wemm"], folder)
        data = CIRRDataset(folder, split="val", for_training=False)
    normalizer = QueryNormalizer(**pipeline()["query_normalizer"])
    for q in data.queries:
        if q.query_id not in stored:
            n = normalizer.normalize(q.modification_text)
            stored[q.query_id] = Stage1Record(q.query_id, q.reference_ids, q.reference_paths, n.canonical_text, list(n.removed_concepts),
                                              q.is_multi_image, n.has_negation, n.is_swap_or_remove, [], [], [], [])
    size = SIZES[which] if which in SIZES else tuple(read(scratch / "visual/size.json"))
    if (len(data.queries), len(data.corpus)) != size:
        raise ValueError(f"Unexpected {which} set: {len(data.queries)} queries, {len(data.corpus)} photos")
    return data, stored


def reference_paths(data: Any) -> list[str]:
    return list(dict.fromkeys(p for q in data.queries for p in q.reference_paths))


def check_card(backbone: Any, card: Row) -> list[float]:
    """The model card prints these cosines, so a wrong prompt, pooling or weight shows here."""
    vectors = l2_normalize(backbone._encode([backbone._messages([], text, "") for text in (*card["queries"], card["document"])], 3))
    found = [round(float(v), 4) for v in vectors[:-1] @ vectors[-1]]
    print("Model card cosines", card["cosines"], "found", found, flush=True)
    if max(abs(a - b) for a, b in zip(found, card["cosines"], strict=True)) > card["tolerance"]:
        raise RuntimeError("WeMM does not reproduce its model card")
    return found


def cut_embedder(backbone: Any, data: Any, cfg: Row) -> Row:
    """Cut the vocabulary and check that every query and photo with the same tokens keeps its vector."""
    queries = {q.query_id: (q.reference_paths, q.modification_text) for q in data.queries}

    def tokens() -> dict[str, list[int]]:
        prompts = backbone.processor.apply_chat_template([backbone._messages(*q, backbone.instruction) for q in queries.values()], tokenize=False)
        return dict(zip(queries, backbone.processor.tokenizer(prompts)["input_ids"], strict=True))

    photos, some = [c.image_path for c in data.corpus[:16]], [*queries][::max(1, len(queries) // 16)]
    before = tokens()

    def vectors() -> tuple[np.ndarray, np.ndarray]:
        return l2_normalize(backbone.encode_images(photos, 16)), l2_normalize(backbone.encode_queries([queries[i] for i in some], 16))

    old = vectors()
    rows = prune_model(backbone.torch_module, backbone.processor)
    other, new = changed(before, tokens(), rows), vectors()
    same = [n for n, i in enumerate(some) if i not in other]
    lowest = min(float((old[0] * new[0]).sum(1).min()), float((old[1] * new[1]).sum(1)[same].min()))
    print(f"Vocabulary {len(rows)} rows, {len(other)} of {len(queries)} queries split differently, lowest cosine {lowest:.6f}", flush=True)
    if len(rows) != cfg["vocabulary"]["embedder"] or lowest < cfg["min_cosine"]:
        raise RuntimeError("The cut vocabulary changes the embedder")
    return {"rows": len(rows), "queries_split_differently": len(other), "lowest_cosine": lowest}


def encode(which: str, model: str, cfg: Row, inputs: dict[str, Path], scratch: Path, out: Path) -> None:
    from embed_lora import encode_all

    data, _ = load_set(which, cfg, inputs, scratch)
    report: Row = {"set": which, "model": model}
    if model == CURRENT:
        settings = pipeline()["retriever"]
        backbone = QwenEmbeddingBackbone({**settings, "image_loader_workers": cfg["embedder"]["image_loader_workers"]})
        wordings = {CURRENT: settings["instruction"]}
    else:
        check_release(inputs["wemm"] / MODEL, cfg["embedder"])
        report |= {key: cfg["embedder"][key] for key in ("name", "revision", "sha256")}
        backbone = WeMMBackbone(inputs["wemm"] / MODEL, cfg["embedder"])
        if parameters(backbone.torch_module) != cfg["embedder"]["parameters"]:
            raise ValueError("Unexpected WeMM size")
        wordings = dict(cfg["embedder"]["query_instructions"])
        if which == "circo":
            wordings = {k: v for k, v in wordings.items() if k == read(out / "visual.json")["wording"]}
        backbone.instruction = next(iter(wordings.values()))
        report["card_cosines"] = check_card(backbone, cfg["embedder"]["card"])
        report["vocabulary"] = cut_embedder(backbone, data, cfg)
    report["parameters"] = parameters(backbone.torch_module)
    folder = new_folder(scratch / f"{which}_{model}")

    def unit(name: str, encoder: Any, values: list[Any]) -> np.ndarray:
        """The embedders normalize in half precision, which leaves lengths off by 0.3%. The FAISS index repeats it in FP32."""
        return l2_normalize(encode_all(name, encoder, values, cfg["embed_batch"]))

    for name, wording in wordings.items():
        backbone.instruction = wording
        vectors = unit(f"Queries, wording {name}", backbone.encode_queries, [(q.reference_paths, q.modification_text) for q in data.queries])
        np.save(folder / f"queries_{name}.npy", vectors)
        np.save(out / f"{which}_{model}_queries_{name}.npy", vectors.astype(np.float16))
    np.save(folder / "references.npy", unit("References", backbone.encode_images, reference_paths(data)))
    started = time.monotonic()
    np.save(folder / "gallery.npy", unit("Gallery", backbone.encode_images, [c.image_path for c in data.corpus]))
    report["photos_per_s"] = round(len(data.corpus) / (time.monotonic() - started), 1)
    save(out / f"encode_{which}_{model}.json", report)
    print(json.dumps(report), flush=True)


def pool(cfg: Row, inputs: dict[str, Path], scratch: Path, out: Path) -> None:
    """Merge the new CIRCO queries into Visual, with the vectors that the current embedder gave to all COCO photos."""
    circo, stored = load_set("circo", cfg, inputs, scratch)
    earlier, _ = load_set("earlier", cfg, inputs, scratch)
    side = load_side(circo, stored, pipeline()["fusion"], scratch / f"circo_{CURRENT}", cfg["embedder"]["device"])
    records = side.search(np.load(scratch / f"circo_{CURRENT}/queries_{CURRENT}.npy"), cfg["depth"])
    report = merged_set(earlier, circo, records, scratch / "visual")
    if len(report["new_queries"]) != cfg["circo"]["new_queries"]:
        raise ValueError(f"Unexpected number of new CIRCO queries: {len(report['new_queries'])}")
    save(scratch / "visual/size.json", [report["queries"], report["gallery"]])
    save(out / "visual_set.json", report)
    print(f"Visual set: {report['queries']} queries, {report['gallery']} photos, {len(report['added_photos'])} of them new", flush=True)


def load_side(data: Any, stored: dict[str, Any], fusion: Row, folder: Path, device: str, known: frozenset[str] = frozenset()) -> Any:
    """Lists and scores of one embedder, from its saved vectors."""
    import torch
    from embed_lora import Validation

    val = Validation(data, stored, fusion)
    val.groups["unseen"] = sorted(n for source in UNSEEN for n in val.groups.get(source, []))
    if known:   # Visual 1212 on one side, the CIRCO queries that it does not hold on the other
        val.groups["new"] = [n for n, q in enumerate(data.queries) if q.query_id not in known]
        val.groups["earlier_non_CIRR"] = [n for n in val.groups["non_CIRR"] if data.queries[n].query_id in known]
    val.gallery = torch.as_tensor(np.load(folder / "gallery.npy"), device=device)
    vectors = torch.as_tensor(np.load(folder / "references.npy"), device=device)
    val.references = dict(zip(reference_paths(data), vectors, strict=True))
    return val


def recall(val: Any, records: list[Any], group: str) -> float:
    """Share of the correct photos that the reranker gets to see."""
    return float(np.mean([len(set(records[n].candidate_ids) & (good := val.labels[records[n].query_id].positive_ids)) / len(good)
                          for n in val.groups[group]]))


def matched_threshold(old: np.ndarray, new: np.ndarray, threshold: float) -> float:
    """The clone threshold of the new vectors that marks as many of the same photo pairs as the old one. Uses no label."""
    marked = int((old > threshold).sum())
    return float(np.sort(new)[::-1][marked]) if marked < len(new) else -1.0


def reference_cosines(val: Any, records: list[Any]) -> np.ndarray:
    """Highest cosine to a reference photo, for photos that another embedder listed."""
    import torch

    rows = [(val.gallery[[val.place[i] for i in r.candidate_ids]] @ torch.stack([val.references[p] for p in r.reference_paths]).T).amax(dim=1)
            for r in records]
    return torch.cat(rows).float().cpu().numpy()


def cluster(record: Any) -> str:
    """Queries about one reference photo, or one i-CIR object, are not independent."""
    return ":".join(record.query_id.split(":")[:2]) if record.query_id.startswith("icir:") else record.reference_ids[0]


def earlier_overlap(records: list[Any], stored: dict[str, Any], held: set[str]) -> float:
    """Without the added COCO photos, the lists of the current embedder must start like the stored ones of Visual 1212."""
    shares = []
    for r in records:
        kept = [i for i in r.candidate_ids if i in held][:50]
        if kept and (before := stored[r.query_id].candidate_ids):
            shares.append(len(set(kept) & set(before)) / len(kept))
    return float(np.mean(shares))


def run_scores(folder: Path) -> dict[tuple[str, str], float]:
    """V10 scores that this notebook has already computed for the visual set."""
    return {(q, i): p for q, i, p in map(json.loads, (folder / "p_yes_new.jsonl").read_text(encoding="utf-8").splitlines())}


def stored_scores(inputs: dict[str, Path]) -> dict[tuple[str, str], float]:
    """V10 scores of earlier runs on Visual 1212. The second file is optional and saves about an hour."""
    lines = (inputs["v10"] / "eval/visual_1212_epoch_1.jsonl").read_text(encoding="utf-8").splitlines()
    found = {(r["query_id"], i): p for r in map(json.loads, lines) for i, p in r["p_yes"].items()}
    extra = inputs.get("scores")
    if extra and extra.is_file():
        found |= {(q, i): p for q, i, p in map(json.loads, extra.read_text(encoding="utf-8").splitlines())}
    print(f"{len(found)} stored V10 scores", flush=True)
    return found


def load_reranker(adapter: Path) -> Any:
    from src.models.reranker import CrossModalReranker

    s = pipeline()["reranker"]
    model = CrossModalReranker(s["model_name"], dtype=s["dtype"], batch_size=s["batch_size"], allow_fallback=False, instruction=s["instruction"],
                               min_pixels=s["min_pixels"], max_pixels=s["max_pixels"], revision=s["revision"])
    if model.using_fallback:
        raise RuntimeError("Expected the real 2B reranker")
    model.attach_adapter({**s["adapter"], "path": str(adapter)})   # checks both SHA-256 values
    model.torch_module.requires_grad_(False).eval()
    return model


def cut_reranker(model: Any) -> list[int]:
    lm = model.torch_module
    rows = prune_model(lm.model, model._processor)
    lm.lm_head.weight = lm.model.language_model.embed_tokens.weight
    vocabulary = model._processor.tokenizer.get_vocab()
    model._score_weight = (lm.lm_head.weight.data[vocabulary["yes"]] - lm.lm_head.weight.data[vocabulary["no"]]).float()
    return rows


def largest_gap(scorer: Any, records: list[Any], known: dict[tuple[str, str], float], limit: float) -> float:
    """Score a few stored pairs again. A changed prompt, adapter or token table shows here."""
    jobs = [(r, rows) for r in records if (rows := [k for k, i in enumerate(r.candidate_ids) if (r.query_id, i) in known][:25])]
    gaps = [abs(p - known[key]) for key, p in scorer.score(jobs).items()]
    print(f"V10 check on {len(gaps)} pairs: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
    if np.mean(gaps) > limit:
        raise RuntimeError("V10 does not reproduce its stored scores")
    return float(max(gaps))


def prompt_tokens(scorer: Any, records: list[Any]) -> dict[str, list[int]]:
    from lora_vision import Pair

    return {r.query_id: scorer.scorer.prompt(Pair((r.query_id, ""), (*r.reference_paths, r.reference_paths[0]), r.canonical_text))[1]
            for r in records}


def compare(old: Any, new: Any, lists: dict[str, list[Any]], cfg: Row) -> Row:
    """Overall of both sides before and after the reranker, and the gain of WeMM per group."""
    report: Row = {"stage1": {}, "final": {}, "gain": {}}
    values: dict[str, dict[str, np.ndarray]] = {"stage1": {}, "final": {}}
    rankings = {}
    for name, val in ((CURRENT, old), (NEW, new)):
        for step, ranked in (("stage1", [r.candidate_ids for r in lists[name]]), ("final", val.fuse(lists[name], cfg["depth"]))):
            report[step][name], values[step][name] = val.measure(ranked)
            rankings[f"{step}_{name}"] = {r.query_id: ids for r, ids in zip(lists[name], ranked, strict=True)}
        for group in val.groups:
            report["stage1"][name][group][f"Recall@{cfg['depth']}"] = round(recall(val, lists[name], group), 6)
    clusters = [cluster(r) for r in lists[CURRENT]]
    for step, sides in values.items():
        report["gain"][step] = {group: paired_gain(sides[NEW][rows], sides[CURRENT][rows], cfg["bootstrap"], cfg["seed"], [clusters[n] for n in rows])
                                for group, rows in old.groups.items() if rows}
    return report | {"rankings": rankings}


def decide(visual: Row, circo: Row | None, speed: float, cfg: Row) -> Row:
    """Apply the rule of the config. WeMM reads all COCO photos only after a pass on Visual."""
    rule = cfg["rule"]
    passed = {"visual_non_CIRR": visual["gain"]["final"]["non_CIRR"]["low"] > rule["visual_non_cirr_low"]}
    minutes = cfg["circo"]["gallery"] / speed / 60
    result: Row = {"passed": passed, "circo_encoding_minutes": round(minutes, 1), "valid_for_submission": False,
                   "run_circo": passed["visual_non_CIRR"] and circo is None and minutes <= cfg["max_circo_minutes"]}
    if circo is not None:
        passed["circo"] = circo["gain"]["final"]["all"]["gain"] >= rule["circo_gain"]
    done = circo is not None or not passed["visual_non_CIRR"]
    return result | {"accepted": all(passed.values()) if done else None}


def rerank(which: str, cfg: Row, inputs: dict[str, Path], scratch: Path, out: Path, started: float) -> None:
    from embed_lora import Reranker

    data, stored = load_set(which, cfg, inputs, scratch)
    fusion, device, deadline = pipeline()["fusion"], cfg["embedder"]["device"], started + 60 * cfg["reranker_stop_minutes"]
    known = frozenset(q["query_id"] for q in read(inputs["base"] / VAL / "queries_val.json"))
    old, new = (load_side(data, stored, fusion, scratch / f"{which}_{name}", device, known) for name in (CURRENT, NEW))
    lists = {CURRENT: old.search(np.load(scratch / f"{which}_{CURRENT}/queries_{CURRENT}.npy"), cfg["depth"])}
    options = {p.stem.removeprefix("queries_"): new.search(np.load(p), cfg["depth"]) for p in sorted((scratch / f"{which}_{NEW}").glob("queries_*.npy"))}
    report: Row = {"set": which, "depth": cfg["depth"], "valid_for_submission": False}
    if which == "visual":
        held = {c["image_id"] for c in read(inputs["base"] / VAL / "corpus_val.json")}
        report["overlap"] = earlier_overlap(lists[CURRENT], stored, held)
        if report["overlap"] < cfg["min_overlap"]:
            raise RuntimeError(f"The current embedder does not reproduce its stored lists: {report['overlap']:.4f}")
        report["wording_recall_cirr"] = {name: recall(new, records, "CIRR") for name, records in options.items()}
        report["wording"] = max(options, key=report["wording_recall_cirr"].get)
        report["clone_threshold"] = matched_threshold(np.concatenate([r.max_ref_sims for r in lists[CURRENT]]),
                                                      reference_cosines(new, lists[CURRENT]), fusion["clone_similarity_threshold"])
        old.p_yes = stored_scores(inputs)
    else:
        old.p_yes = stored_scores(inputs) | run_scores(out / "visual_scores_whole")
        earlier = read(out / "visual.json")
        report |= {key: earlier[key] for key in ("wording", "clone_threshold")}
    lists[NEW] = options[report["wording"]]
    new.fusion = {**fusion, "clone_similarity_threshold": report["clone_threshold"]}
    print({k: v for k, v in report.items()}, flush=True)

    model = load_reranker(inputs["v10"] / "epoch_1")
    whole = Reranker(SimpleNamespace(reranker=model), cfg["scorer"], scratch, new_folder(out / f"{which}_scores_whole"))
    scored = [r for r in lists[CURRENT] if any((r.query_id, i) in old.p_yes for i in r.candidate_ids)]
    trial = [next(r for r in scored if len(r.reference_ids) == n) for n in sorted({len(r.reference_ids) for r in scored})]
    if trial:
        report["largest_score_gap"] = largest_gap(whole, trial, old.p_yes, cfg["max_score_gap"])
    if not whole.fill("Current embedder", old, lists[CURRENT], cfg["depth"], deadline):
        raise TimeoutError("No time left for the current embedder")

    before = prompt_tokens(whole, lists[NEW])
    rows = cut_reranker(model)
    cut = Reranker(SimpleNamespace(reranker=model), cfg["scorer"], scratch, new_folder(out / f"{which}_scores_cut"))
    cut.cache = whole.cache   # vision features do not depend on the vocabulary
    other = changed(before, prompt_tokens(cut, lists[NEW]), rows)
    total = parameters(model.torch_module) + read(out / f"encode_{which}_{NEW}.json")["parameters"]
    report |= {"reranker_rows": len(rows), "queries_split_differently": len(other), "total_parameters": total}
    if len(rows) != cfg["vocabulary"]["reranker"] or total != cfg["total_parameters"]:
        raise RuntimeError(f"Unexpected size after the cut: {len(rows)} rows, {total} parameters")
    report["largest_score_gap_after_cut"] = largest_gap(cut, [r for r in lists[CURRENT] if r.query_id not in other][:2], old.p_yes, cfg["max_score_gap"])
    new.p_yes = {key: p for key, p in old.p_yes.items() if key[0] not in other}
    if which == "circo":
        new.p_yes |= run_scores(out / "visual_scores_cut")
    if not cut.fill("WeMM", new, lists[NEW], cfg["depth"], deadline):
        raise TimeoutError("No time left for WeMM")

    report |= compare(old, new, lists, cfg)
    save(out / f"rankings_{which}.json", report.pop("rankings"))
    save(out / f"{which}.json", report)
    speed = read(out / f"encode_visual_{NEW}.json")["photos_per_s"]
    summary = decide(read(out / "visual.json"), report if which == "circo" else None, speed, cfg)
    save(out / "summary.json", summary)
    for step in ("stage1", "final"):
        print(which, step, {name: {g: v["Overall_Score"] for g, v in report[step][name].items()} for name in (CURRENT, NEW)}, flush=True)
        print(which, step, "gain", report["gain"][step], flush=True)
    print(json.dumps(summary, indent=1), flush=True)


def new_folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(stage: str, which: str, model: str, cfg: Row, inputs: dict[str, str], scratch: str, out: str, started: float) -> None:
    import torch

    torch.set_num_threads(4)
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    paths = {k: Path(v) for k, v in inputs.items()}
    if stage == "encode":
        encode(which, model, cfg, paths, new_folder(Path(scratch)), new_folder(Path(out)))
    elif stage == "pool":
        pool(cfg, paths, new_folder(Path(scratch)), new_folder(Path(out)))
    else:
        rerank(which, cfg, paths, new_folder(Path(scratch)), new_folder(Path(out)), started)
