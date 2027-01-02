"""Kaggle run: train a query-side LoRA for the Stage 1 embedder and measure it with the frozen V10 reranker.

1. Encode the Visual 1212 and train galleries once with the original embedder.
2. Train the LoRA on query vectors only. The gallery vectors never change.
3. After every epoch, measure four LoRA strengths on all 1212 validation queries.
4. Rerank the best ones and the original model at depths 50 and 100. V10 scores are cached per pair.
Every stage writes its result at once, so a run that is cut short still leaves what it finished.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from embed_lora_plan import (
    Row, Sample, choose_finalists, losses, make_sample, natural_text, overall, paired_gain, points, rate, verdict,
)
from lora_data import CONFIGS, Guard, read, save, sha
from lora_v10_plan import TRAIN
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.models.shared_qwen import EMBEDDING_MODEL, LICENSE
from src.pipeline.stages import Stage1Record, fuse_record

VAL, PIPELINE = "cir_split_1212_val", "shared_qwen_lora_v10.yaml"
SHARED_TOTAL = 3_571_807_232   # shared Qwen with the V10 reranker adapter


def settings() -> Row:
    path = CONFIGS / "embed_lora.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            "The Qwen Embed LoRA experiment is retired. Restore configs/embed_lora.yaml from Git commit 7df5a1e to replay it."
        )
    return yaml.safe_load(path.read_bytes())


def attach(embedder: Any, cfg: Row) -> tuple[Any, list[torch.nn.Parameter]]:
    """Add the LoRA to the decoder of the embedder in place. Vision and token embedding also serve the reranker."""
    from peft import LoraConfig, get_peft_model

    embedder.requires_grad_(False).eval()
    targets = [name for name, layer in embedder.named_modules()
               if name.startswith("language_model.layers.") and isinstance(layer, torch.nn.Linear)
               and name.rsplit(".", 1)[-1] in cfg["projections"]]
    if len(targets) != len(cfg["projections"]) * len(embedder.language_model.layers):
        raise ValueError("Unexpected decoder projections")
    model = get_peft_model(embedder, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], bias="none", lora_dropout=0.0,
                                                target_modules=targets))
    weights = []
    for name, weight in embedder.named_parameters():
        if weight.requires_grad:
            if not name.startswith("language_model.layers.") or ".lora_" not in name:
                raise ValueError(f"Unfrozen weight {name}")
            weight.data = weight.data.float()
            weights.append(weight)
    if len(weights) != 2 * len(targets) or sum(w.numel() for w in weights) != cfg["parameters"]:
        raise ValueError("Wrong adapter size")
    return model.eval(), weights


def set_strength(model: Any, value: float, cfg: Row) -> None:
    from peft.tuners.lora import LoraLayer

    for layer in model.modules():
        if isinstance(layer, LoraLayer):
            layer.scaling["default"] = cfg["alpha"] / cfg["rank"] * value


def save_adapter(model: Any, folder: Path, strength: float = 1.0) -> str:
    """Store the adapter with its strength folded into the weights, so any loader gives the measured scale."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    state = {k: (v * strength if "lora_B" in k else v).detach().cpu().contiguous().clone()
             for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    config = model.peft_config["default"]
    config.base_model_name_or_path, config.inference_mode = EMBEDDING_MODEL, True
    config.save_pretrained(folder)
    config.inference_mode = False
    save_file(state, folder / "adapter_model.safetensors")
    return sha(folder / "adapter_model.safetensors")


def load_adapter(model: Any, folder: Path, expected: str) -> None:
    """Load a stored adapter into the attached LoRA. Its strength is already in the weights."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    file = folder / "adapter_model.safetensors"
    if sha(file) != expected:
        raise ValueError("Unexpected adapter")
    state = load_file(file)
    set_peft_model_state_dict(model, state)
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if loaded.keys() != state.keys() or not all(torch.equal(loaded[k].cpu(), v) for k, v in state.items()):
        raise ValueError("The adapter was not loaded completely")


def load_pipeline(folders: dict[str, Path], cfg: Row) -> tuple[Any, Row, Any, list[torch.nn.Parameter], Row]:
    """The real V10 pipeline with the query LoRA attached to its embedder, and its exact parameter audit."""
    from src.pipeline.cir_pipeline import AutonomousCIRPipeline

    shared = yaml.safe_load((CONFIGS / PIPELINE).read_bytes())
    shared["reranker"]["adapter"]["path"] = str(folders["v10"] / "epoch_1")
    shared["retriever"]["image_loader_workers"] = cfg["loader_workers"]
    pipe = AutonomousCIRPipeline(shared, allow_local_fallback=False)
    if pipe.fallback_components or not pipe.adapter_loaded:
        raise RuntimeError("Expected both real models and the V10 adapter")
    pipe.reranker.torch_module.requires_grad_(False).eval()
    model, weights = attach(pipe.backbone.torch_module, cfg)
    pipe.auditor.register_component("Stage-1 query LoRA", f"{EMBEDDING_MODEL} LoRA", LICENSE, cfg["parameters"],
                                    torch.nn.ParameterList(weights), "float32")
    audit = pipe.auditor.verify_all()
    if pipe.auditor.total_parameters != SHARED_TOTAL + cfg["parameters"]:
        raise ValueError("Unexpected parameter total")
    return pipe, shared, model, weights, audit


class QueryBatches:
    """Prepare query inputs on CPU threads, a few forwards ahead of the GPU."""

    def __init__(self, backbone: Any, workers: int) -> None:
        self.backbone = backbone
        self.images, self.steps = ThreadPoolExecutor(workers), ThreadPoolExecutor(2)

    def prepare(self, samples: list[Sample], texts: list[str]) -> Any:
        from qwen_vl_utils import extract_vision_info, fetch_image

        b = self.backbone
        chats = [b._messages(s.paths, text, b.instruction) for s, text in zip(samples, texts, strict=True)]
        prompts = b.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
        images = list(self.images.map(partial(fetch_image, image_patch_size=16), extract_vision_info(chats)))
        return b.processor(text=prompts, images=images, padding=True, truncation=True, max_length=b.max_length,
                           do_resize=False, return_tensors="pt")

    def submit(self, samples: list[Sample], texts: list[str]) -> Any:
        return self.steps.submit(self.prepare, samples, texts)


def query_vectors(backbone: Any, inputs: Any) -> torch.Tensor:
    """Same pooling as QwenEmbeddingBackbone, with gradients for the LoRA weights."""
    inputs = inputs.to(backbone.device)
    with torch.autocast("cuda", dtype=torch.bfloat16) if backbone.device == "cuda" else nullcontext():
        hidden = backbone.torch_module(**inputs, use_cache=False).last_hidden_state
    last = inputs["attention_mask"].sum(dim=1) - 1   # the processor pads on the right
    return F.normalize(hidden[torch.arange(len(last), device=hidden.device), last].float(), dim=-1)


class Trainer:
    def __init__(self, backbone: Any, model: Any, weights: list[Any], gallery: torch.Tensor, samples: list[Sample],
                 cfg: Row, log: Path) -> None:
        self.backbone, self.model, self.weights, self.gallery = backbone, model, weights, gallery
        self.samples, self.cfg, self.log = samples, cfg, log
        self.batches = QueryBatches(backbone, cfg["loader_workers"])
        self.per_epoch = math.ceil(len(samples) / cfg["batch"])
        self.total = self.per_epoch * cfg["epochs"]
        self.step, self.micro, self.ooms = 0, cfg["micro"], 0
        self.optimizer = torch.optim.AdamW(weights, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"],
                                           weight_decay=cfg["decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: rate(step, self.total, cfg["warmup"]))

    def backward(self, samples: list[Sample], texts: list[str], ready: list[Any] | None = None) -> torch.Tensor:
        """Accumulate the exact batch gradient over small forwards. Returns the unweighted losses per query."""
        mass, parts = sum(s.weight for s in samples), []
        for n, start in enumerate(range(0, len(samples), self.micro)):
            part = samples[start:start + self.micro]
            inputs = ready[n].result() if ready else self.batches.prepare(part, texts[start:start + self.micro])
            values = losses(query_vectors(self.backbone, inputs) @ self.gallery.T, part, self.cfg["loss"])
            weight = values.new_tensor([s.weight for s in part])
            total = values @ values.new_tensor([self.cfg["loss"]["kl_weight"], self.cfg["loss"]["nce_weight"]])
            ((total * weight).sum() / mass).backward()
            parts.append(values.detach())
        return torch.cat(parts)

    def advance(self, samples: list[Sample], texts: list[str], ready: list[Any]) -> tuple[torch.Tensor, float]:
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                values = self.backward(samples, texts, ready)
                break
            except torch.cuda.OutOfMemoryError:
                self.ooms, ready = self.ooms + 1, None
                if self.micro == 1:
                    raise
                self.micro = max(1, self.micro // 2)
            gc.collect()
            torch.cuda.empty_cache()
            print("Out of memory. Queries per forward:", self.micro, flush=True)
        norm = torch.nn.utils.clip_grad_norm_(self.weights, self.cfg["clip"], error_if_nonfinite=True).item()
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return values, norm

    def epoch(self, number: int, deadline: float) -> bool:
        cfg, order = self.cfg, list(range(len(self.samples)))
        random.Random(f"{cfg['seed']}|{number}").shuffle(order)
        groups = [[self.samples[i] for i in order[at:at + cfg["batch"]]] for at in range(0, len(order), cfg["batch"])]
        texts = [[natural_text(s.text, s.query_id, number, cfg["queries"]["marker_rate"]) for s in g] for g in groups]
        ahead: dict[int, tuple[int, list[Any]]] = {}
        seen: dict[str, list[torch.Tensor]] = defaultdict(list)
        started = time.monotonic()
        for n, group in enumerate(groups):
            if time.monotonic() > deadline:
                return False
            for k in range(n, min(n + 3, len(groups))):
                if k not in ahead:
                    ahead[k] = self.micro, [self.batches.submit(groups[k][at:at + self.micro], texts[k][at:at + self.micro])
                                            for at in range(0, len(groups[k]), self.micro)]
            size, ready = ahead.pop(n)
            values, norm = self.advance(group, texts[n], ready if size == self.micro else None)
            for s, value in zip(group, values, strict=True):
                seen[s.source].append(value)
                seen["all"].append(value)
            if self.step % cfg["log_steps"] == 0 or n + 1 == len(groups):
                entry = {"step": self.step, "of": self.total, "epoch": number, "grad_norm": round(norm, 4), "ooms": self.ooms,
                         "queries_per_s": round((n + 1) * cfg["batch"] / (time.monotonic() - started), 1),
                         "kl_nce": {k: [round(x, 4) for x in torch.stack(v).mean(0).tolist()] for k, v in sorted(seen.items())}}
                with self.log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(entry, flush=True)
                seen.clear()
        return True


class Validation:
    """Visual 1212 lists from fixed gallery vectors, metrics per group and cached V10 probabilities."""

    def __init__(self, data: Any, stored: dict[str, Stage1Record], fusion: Row) -> None:
        self.queries, self.labels, self.fusion = data.queries, data.qrels, fusion
        self.ids, self.paths = [c.image_id for c in data.corpus], [c.image_path for c in data.corpus]
        self.place = {i: n for n, i in enumerate(self.ids)}
        self.stored, self.p_yes = stored, {}
        self.groups: dict[str, list[int]] = defaultdict(list)
        sources = {r["query_id"]: r["source"] for r in read(Path(data.root_dir) / "queries_val.json")}
        for n, q in enumerate(self.queries):
            if stored[q.query_id].reference_ids != q.reference_ids:
                raise ValueError(f"The stored shortlist has other references: {q.query_id}")
            source = sources[q.query_id]
            for name in ("all", source, f"refs_{len(q.reference_ids)}", *([] if source == "CIRR" else ["non_CIRR"])):
                self.groups[name].append(n)
        self.gallery = self.references = None

    def encode(self, backbone: Any, batch: int) -> None:
        self.gallery = torch.as_tensor(encode_all("Validation gallery", backbone.encode_images, self.paths, batch), device=backbone.device)
        names = list(dict.fromkeys(p for q in self.queries for p in q.reference_paths))
        vectors = encode_all("Validation references", backbone.encode_images, names, batch)
        self.references = {p: torch.as_tensor(v, device=backbone.device) for p, v in zip(names, vectors, strict=True)}

    def search(self, vectors: np.ndarray, depth: int) -> list[Stage1Record]:
        records = []
        queries = torch.as_tensor(vectors, device=self.gallery.device)
        for q, vector in zip(self.queries, queries, strict=True):
            scores = self.gallery @ vector
            scores[[self.place[i] for i in q.reference_ids if i in self.place]] = -2.0
            top = scores.topk(depth)
            near = (self.gallery[top.indices] @ torch.stack([self.references[p] for p in q.reference_paths]).T).amax(dim=1)
            rows, old = top.indices.tolist(), self.stored[q.query_id]
            records.append(Stage1Record(
                q.query_id, list(q.reference_ids), list(q.reference_paths), old.canonical_text, old.removed_concepts,
                old.is_multi_image, old.has_negation, old.is_swap_or_remove, [self.ids[k] for k in rows],
                [self.paths[k] for k in rows], top.values.tolist(), near.tolist()))
        return records

    def measure(self, rankings: list[list[str]]) -> tuple[Row, np.ndarray]:
        report = {}
        for name, rows in self.groups.items():
            predictions = [QueryPrediction(self.queries[n].query_id, rankings[n][:50]) for n in rows]
            result = evaluate_predictions(predictions, {p.query_id: self.labels[p.query_id] for p in predictions}, precision=6)
            report[name] = {k: result[k] for k in ("Overall_Score", "mAP@10", "Recall@10", "Recall@50")}
        values = np.array([points(r, set(self.labels[q.query_id].positive_ids)) for q, r in zip(self.queries, rankings, strict=True)])
        if abs(float(overall(values)) - report["all"]["Overall_Score"]) > 1e-4:
            raise ValueError("The two Overall formulas disagree")
        return report, values

    def fuse(self, records: list[Stage1Record], depth: int) -> list[list[str]]:
        result = []
        for r in records:
            cut = Stage1Record.from_json(r.to_json())
            for key in ("candidate_ids", "candidate_paths", "stage1_scores", "max_ref_sims"):
                setattr(cut, key, getattr(r, key)[:depth])
            probs = {i: self.p_yes[r.query_id, i] for i in cut.candidate_ids}
            result.append([c.image_id for c in fuse_record(cut, probs, self.fusion, 50)])
        return result

    def missing(self, records: list[Stage1Record], depth: int) -> list[tuple[Stage1Record, list[int]]]:
        jobs = [(r, [k for k, i in enumerate(r.candidate_ids[:depth]) if (r.query_id, i) not in self.p_yes]) for r in records]
        return [(r, rows) for r, rows in jobs if rows]


def encode_all(name: str, encode: Any, values: list[Any], batch: int) -> np.ndarray:
    started, parts = time.monotonic(), []
    for start in range(0, len(values), 8192):
        parts.append(encode(values[start:start + 8192], batch))
        print(f"{name}: {min(start + 8192, len(values))}/{len(values)} in {time.monotonic() - started:.0f}s", flush=True)
    vectors = np.concatenate(parts)
    if vectors.shape[0] != len(values) or not np.isfinite(vectors).all():
        raise RuntimeError(f"Invalid vectors: {name}")
    return vectors


class Reranker:
    """The V10 scorer of the earlier validation run, so new probabilities match the stored ones."""

    def __init__(self, pipe: Any, cfg: Row, scratch: Path, out: Path) -> None:
        from lora_vision import Cache, Pair, Scorer

        os.environ["CIR_VISION_RAM_ONLY"] = "1"
        self.pair, self.cfg, self.out = Pair, cfg, out
        self.scorer = Scorer(pipe.reranker, cfg, {})
        self.scorer.model.eval()
        self.cache = Cache(scratch / "vision", cfg, [])
        self.tokens, self.limit = cfg["tokens"], cfg["max_pairs"]
        self.adaptive = bool(cfg.get("vram_tiers")) and torch.cuda.is_available()
        if self.adaptive:
            free_gib = torch.cuda.mem_get_info()[0] / (1 << 30)
            for tier in sorted(cfg["vram_tiers"], key=lambda t: t["free_gib"]):
                if free_gib >= tier["free_gib"]:
                    self.tokens, self.limit = tier["tokens"], tier["max_pairs"]
            print(f"V10: {free_gib:.1f} GiB free, up to {self.tokens} padded tokens / {self.limit} pairs, "
                  f"prefetch_images={cfg.get('prefetch_images', False)}", flush=True)

    @torch.inference_mode()
    def score(self, jobs: list[tuple[Stage1Record, list[int]]]) -> dict[tuple[str, str], float]:
        pairs = [self.pair((r.query_id, r.candidate_ids[k]), (*r.reference_paths, r.candidate_paths[k]), r.canonical_text)
                 for r, rows in jobs for k in rows]
        self.scorer.keys.update({p: p for pair in pairs for p in pair.images})
        while True:
            try:
                return self._forward(pairs)
            except torch.cuda.OutOfMemoryError:
                if not self.adaptive or self.limit <= 1:
                    raise
                # Keep room for a single long prompt. The pair ceiling can fall to one.
                self.tokens = max(self.cfg["tokens"], self.tokens // 2)
                self.limit = max(1, self.limit // 2)
                print(f"V10 OOM: retrying {len(pairs)} pairs at {self.tokens} tokens / {self.limit} pairs", flush=True)
            torch.cuda.empty_cache()

    def _forward(self, pairs: list[Any]) -> dict[tuple[str, str], float]:
        """Commit no partial probabilities if a later batch needs a smaller limit."""
        found = {}
        for chunk, logits, _, _ in self.scorer.score(pairs, self.cache, self.tokens, self.limit):
            found.update((pair.key, p) for pair, p in zip(chunk, logits.sigmoid().tolist(), strict=True))
        if len(found) != len(pairs) or not all(0 <= p <= 1 for p in found.values()):
            raise RuntimeError("Invalid V10 scores")
        return found

    def fill(self, name: str, val: Validation, records: list[Stage1Record], depth: int, deadline: float) -> bool:
        jobs, started = val.missing(records, depth), time.monotonic()
        total, done = sum(len(rows) for _, rows in jobs), 0
        with (self.out / "p_yes_new.jsonl").open("a", encoding="utf-8") as stream:
            for at in range(0, len(jobs), 8):
                if time.monotonic() > deadline:
                    print(f"{name}: stopped at the time limit, {done}/{total} pairs", flush=True)
                    return False
                found = self.score(jobs[at:at + 8])
                val.p_yes.update(found)
                for (query_id, image_id), p in found.items():
                    stream.write(json.dumps([query_id, image_id, p]) + "\n")
                done += len(found)
                if at // 8 % 20 == 0:
                    print(f"{name}: {done}/{total} pairs in {time.monotonic() - started:.0f}s", flush=True)
        print(f"{name}: {total} new pairs in {time.monotonic() - started:.0f}s", flush=True)
        return True


def guard_sources(folders: dict[str, Path]) -> None:
    """Check the train inputs before any of them is opened (DR-02).

    The base folder itself also holds the validation split, which is marked and must stay marked.
    """
    for path in (folders["base"] / TRAIN, *(folders[name] for name in ("round1", "supplement", "pack"))):
        Guard.assert_trainable("Embedder LoRA", path)


def guard_photos(paths: dict[str, str]) -> None:
    """Check one photo of every folder, whose parents hold any evaluation-only marker."""
    for path in {os.path.dirname(p): p for p in paths.values()}.values():
        Guard.assert_trainable("Embedder LoRA", path)


def train_gallery(backbone: Any, val: Validation, photos: list[str], batch: int) -> torch.Tensor:
    """Vectors of the train gallery. Photos that the validation gallery also holds are not encoded again."""
    known = {os.path.normpath(p): n for n, p in enumerate(val.paths)}
    rows = [known.get(os.path.normpath(p), -1) for p in photos]
    new = [n for n, row in enumerate(rows) if row < 0]
    print(f"Train gallery: {len(rows) - len(new)} vectors reused, {len(new)} to encode", flush=True)
    result = val.gallery[torch.tensor(rows, device=val.gallery.device)]   # row -1 is a placeholder
    if new:
        result[new] = torch.as_tensor(encode_all("Train gallery", backbone.encode_images, [photos[n] for n in new], batch), device=result.device)
    return result


def load_pack(path: Path, folders: dict[str, Path], scratch: Path, expected: str) -> tuple[list[Row], np.ndarray, list[str], dict[str, str]]:
    """Read the train queries and place every photo. Photos of the earlier packs are unpacked first."""
    guard_sources(folders)
    if sha(path) != expected:
        raise ValueError("Unexpected train pack")
    with ZipFile(path) as archive:
        data = json.loads(archive.read("manifest.json"))
        archive.extractall(scratch / "own", [n for n in archive.namelist() if n.startswith("photos/")])
        archive.extract("nearest_100.npy", scratch)
    roots = {"base": folders["base"], "own": scratch / "own"}
    for name in ("round1", "supplement"):
        wanted = sorted({file for where, file in data["files"].values() if where == name})
        if any(Path(file).is_absolute() or ".." in Path(file).parts for file in wanted):
            raise ValueError("Unexpected photo path")
        with ZipFile(folders[name]) as archive:
            archive.extractall(scratch / name, wanted)
        roots[name] = scratch / name
    paths = {i: str(roots[where] / file) for i, (where, file) in data["files"].items()}
    with ThreadPoolExecutor(32) as pool:
        lost = [i for i, there in zip(paths, pool.map(os.path.isfile, paths.values()), strict=True) if not there]
    if lost:
        raise FileNotFoundError(f"{len(lost)} photos are missing, first {lost[:3]}")
    guard_photos(paths)
    Guard.assert_no_eval_overlap("Embedder LoRA", paths)
    return data["queries"], np.load(scratch / "nearest_100.npy"), data["gallery_ids"], paths


def run(folders: dict[str, Path], out: Path, scratch: Path, started: float, provenance: Row) -> None:
    from src.data.cirr_dataset import CIRRDataset

    cfg = settings()
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    summary: Row = {"provenance": provenance, "config": cfg, "valid_for_submission": False, "finished": [], "stage1": {}, "final": {}}

    def done(stage: str) -> None:
        summary["finished"].append(stage)
        summary["minutes"] = round((time.monotonic() - started) / 60, 1)
        save(out / "summary.json", summary)
        print(f"== {stage} at {summary['minutes']} min", flush=True)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    queries, nearest, gallery_ids, paths = load_pack(folders["pack"], folders, scratch, provenance["pack_sha256"])
    place = {i: n for n, i in enumerate(gallery_ids)}
    samples = [make_sample(q, row, place, paths, cfg["queries"]) for q, row in zip(queries, nearest, strict=True)]

    pipe, shared, model, weights, summary["parameters"] = load_pipeline(folders, cfg)
    backbone = pipe.backbone
    data = CIRRDataset(folders["base"] / VAL, split="val", for_training=False)
    evaluation = folders["v10"] / "eval"
    stored = {r.query_id: r for line in (evaluation / "visual_1212_stage1.jsonl").read_text(encoding="utf-8").splitlines()
              if (r := Stage1Record.from_json(line))}
    val = Validation(data, stored, shared["fusion"])
    if (len(val.queries), len(val.ids), len(val.groups["non_CIRR"])) != (1212, 32334, 512):
        raise ValueError("Unexpected Visual 1212 split")
    if set(paths) & {i for q in val.queries for i in (*q.reference_ids, *data.qrels[q.query_id].positive_ids)}:
        raise ValueError("A train photo belongs to a validation query")
    old_scores = {(r["query_id"], i): p for line in (evaluation / "visual_1212_epoch_1.jsonl").read_text(encoding="utf-8").splitlines()
                  if (r := json.loads(line)) for i, p in r["p_yes"].items()}

    # Try the whole path on real photos first: a late failure would waste the GPU time before it.
    reranker = Reranker(pipe, cfg["scorer"], scratch, out)
    trial = [Stage1Record.from_json(stored[q.query_id].to_json()) for q in (val.queries[0], *[q for q in val.queries if len(q.reference_ids) > 1][:2], val.queries[-1])]
    for r in trial:
        r.reference_paths = next(q.reference_paths for q in val.queries if q.query_id == r.query_id)
        r.candidate_paths = [val.paths[val.place[i]] for i in r.candidate_ids]
    gaps = [abs(p - old_scores[key]) for key, p in reranker.score([(r, list(range(50))) for r in trial]).items()]
    print(f"V10 check: mean gap {np.mean(gaps):.5f}, largest {max(gaps):.5f}", flush=True)
    if np.mean(gaps) > cfg["evaluation"]["max_score_gap"]:
        raise RuntimeError("V10 does not reproduce its stored scores")
    longest = sorted(samples, key=lambda s: (-len(s.paths), -len(s.text)))[:cfg["micro"]]
    dummy = F.normalize(torch.randn(len(gallery_ids), backbone.embed_dim, device=backbone.device), dim=-1)
    trainer = Trainer(backbone, model, weights, dummy, samples, cfg, out / "train.jsonl")
    trainer.backward(longest, [s.text for s in longest])
    norms = [w.grad.norm().item() for w in weights if w.grad is not None]
    if len(norms) != len(weights) or not all(map(math.isfinite, norms)) or not any(norms):
        raise RuntimeError("The LoRA receives no gradient")
    if any(p.grad is not None for p in backbone.torch_module.visual.parameters()):
        raise RuntimeError("The shared vision encoder must stay frozen")
    trainer.optimizer.zero_grad(set_to_none=True)
    print(f"Train check: peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    done("checks")

    depth = max(cfg["evaluation"]["depths"])
    with model.disable_adapter():
        val.encode(backbone, cfg["embed_batch"])
        base_queries = encode_all("Validation queries", backbone.encode_queries,
                                  [(q.reference_paths, q.modification_text) for q in val.queries], cfg["query_batch"])
        lists = {"base": val.search(base_queries, depth)}
        overlap = np.mean([len(set(r.candidate_ids[:50]) & set(stored[r.query_id].candidate_ids)) / 50 for r in lists["base"]])
        base_report, _ = val.measure([r.candidate_ids for r in lists["base"]])
        summary["stage1"]["base"] = {**base_report, "stored_overlap": round(float(overlap), 4)}
        print("Base Stage 1", base_report["all"], "overlap with the stored shortlist", overlap, flush=True)
        if overlap < cfg["evaluation"]["min_overlap"]:
            raise RuntimeError("The embedder does not reproduce the stored shortlist")
        done("validation gallery")
        trainer.gallery = train_gallery(backbone, val, [paths[i] for i in gallery_ids], cfg["embed_batch"])
    del dummy
    vectors = out / "vectors"
    vectors.mkdir(exist_ok=True)
    np.save(vectors / "visual_gallery.npy", val.gallery.half().cpu().numpy())
    np.save(vectors / "visual_base_queries.npy", base_queries.astype(np.float16))
    save(vectors / "visual_ids.json", {"gallery": val.ids, "queries": [q.query_id for q in val.queries]})
    done("train gallery")

    summary["samples"] = {s: sum(x.source == s for x in samples) for s in sorted({x.source for x in samples})}
    summary["trained_epochs"] = 0
    for number in range(1, cfg["epochs"] + 1):
        set_strength(model, 1.0, cfg)
        try:
            finished = trainer.epoch(number, started + cfg["train_minutes"] * 60)
        except Exception as error:   # the epochs before this one are still worth measuring
            traceback.print_exc()
            summary["training_error"] = f"epoch {number}, step {trainer.step}: {error!r}"
            break
        if not finished:
            print("Training stopped at its time limit", flush=True)
            break
        summary["trained_epochs"] = number
        summary[f"adapter_sha256_epoch_{number}"] = save_adapter(model, out / f"epoch_{number}")
        for strength in cfg["evaluation"]["strengths"]:
            set_strength(model, strength, cfg)
            name = f"epoch{number}-strength{strength:g}"
            encoded = backbone.encode_queries([(q.reference_paths, q.modification_text) for q in val.queries], cfg["query_batch"])
            np.save(vectors / f"{name}.npy", encoded.astype(np.float16))
            lists[name] = val.search(encoded, depth)
            summary["stage1"][name], _ = val.measure([r.candidate_ids for r in lists[name]])
            print(name, {g: summary["stage1"][name][g]["Recall@50"] for g in ("all", "non_CIRR", "CIRR", "MERIT", "FashionIQ", "i-CIR")}, flush=True)
        done(f"epoch {number}")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    candidates = {k: v for k, v in summary["stage1"].items() if k != "base"}
    finalists = choose_finalists(summary["stage1"]["base"], candidates, cfg["evaluation"]["finalists"])
    summary["finalists"] = finalists
    print("Finalists", finalists or "none: no candidate raises Recall@50 on all queries and outside CIRR", flush=True)
    val.p_yes.update(old_scores)
    small, large = min(cfg["evaluation"]["depths"]), depth
    plan = [("base", small), *[(f, small) for f in finalists[:1]], ("base", large), *[(f, large) for f in finalists[:1]],
            *[(f, d) for f in finalists[1:] for d in (small, large)]]
    points_of: dict[str, np.ndarray] = {}
    for name, size in plan:
        if not reranker.fill(f"{name}@{size}", val, lists[name], size, started + cfg["stop_minutes"] * 60):
            break
        rankings = val.fuse(lists[name], size)
        key = f"{name}@{size}"
        summary["final"][key], points_of[key] = val.measure(rankings)
        save(out / f"ranking_{key}.json", {q.query_id: r for q, r in zip(val.queries, rankings, strict=True)})
        # The same depth shows what the LoRA adds. The small base depth shows the change from the current pipeline.
        gains = {f"{reference}/{group}": paired_gain(points_of[key][val.groups[group]], points_of[reference][val.groups[group]],
                                                     cfg["evaluation"]["bootstrap"], cfg["seed"])
                 for reference in dict.fromkeys((f"base@{size}", f"base@{small}")) if reference != key for group in ("all", "non_CIRR")}
        summary["final"][key]["gain_over"] = gains
        print(key, summary["final"][key]["all"], gains, flush=True)
        done(f"reranked {key}")
    summary["verdict"] = verdict({k: v for k, v in summary["final"].items() if f"base@{k.rsplit('@', 1)[1]}" in summary["final"]})
    best = summary["verdict"]["best"]
    if best and not best.startswith("base@"):
        epoch, strength = best.split("@")[0].removeprefix("epoch").split("-strength")
        from safetensors.torch import load_file, save_file

        shutil.copytree(out / f"epoch_{epoch}", out / "chosen", dirs_exist_ok=True)
        file = out / "chosen/adapter_model.safetensors"
        save_file({k: v * float(strength) if "lora_B" in k else v for k, v in load_file(file).items()}, file)
        summary["chosen_adapter_sha256"] = sha(file)
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    done("complete")
    print(json.dumps({"verdict": summary["verdict"], "final": {k: v["all"] for k, v in summary["final"].items()}}, indent=1), flush=True)
