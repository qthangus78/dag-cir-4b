"""Second Kaggle run: a LoRA for the gallery photos, trained against the locked query LoRA of embed_lora.py.

Query vectors are computed once and stay fixed. Every step encodes the photos of 32 queries, and each query is compared
with all of them. Vectors kept from earlier steps are not used as negatives: photos could then lower the loss by moving
together, which changes no ranking. The run stops at once when the first run accepted no query LoRA.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

import embed_lora as first
from embed_lora_plan import Row, Sample, choose_finalists, losses, make_sample, natural_text, paired_gain, rate, verdict
from lora_data import CONFIGS, read, save, sha
from src.models.shared_qwen import EMBEDDING_MODEL, LICENSE
from src.pipeline.stages import Stage1Record

QUERY = "query"   # the locked query LoRA with the original photo vectors: the reference of this run


def settings() -> Row:
    return first.settings() | yaml.safe_load((CONFIGS / "embed_lora_image.yaml").read_text(encoding="utf-8"))


def reset_adapter(model: Any) -> None:
    """Start a new LoRA in the same layers. The query vectors are already computed, so one adapter is enough in memory."""
    from peft.tuners.lora import LoraLayer

    for layer in model.modules():
        if isinstance(layer, LoraLayer):
            layer.reset_lora_parameters("default", True)


def live_photos(samples: list[Sample], size: int, seed: object) -> tuple[list[int], list[Sample]]:
    """Photos of one step, and the samples with positions among them. Every known relation between photos is kept."""
    drawn = []
    for s in samples:
        rng, positives = random.Random(f"{seed}|{s.query_id}"), s.positives.tolist()
        others = [n for n in s.listed.tolist() if n not in positives]
        targets = rng.sample(positives, min(2, len(positives)))
        drawn.append((targets, rng.sample(others, min(size - len(targets), len(others)))))
    live = sorted({n for row in drawn for part in row for n in part})
    at = {n: k for k, n in enumerate(live)}
    local = []
    for s, (targets, others) in zip(samples, drawn, strict=True):
        score, hard = dict(zip(s.listed.tolist(), s.teacher.tolist())), dict(zip(s.hard.tolist(), s.hard_log_weight.tolist()))
        shared = [n for n in hard if n in at]
        local.append(replace(
            s, positives=torch.tensor([at[n] for n in targets]), hidden=torch.tensor([at[n] for n in s.hidden.tolist() if n in at]),
            hard=torch.tensor([at[n] for n in shared], dtype=torch.long), hard_log_weight=torch.tensor([hard[n] for n in shared]),
            listed=torch.tensor([at[n] for n in (*targets, *others)]), teacher=torch.tensor([score[n] for n in (*targets, *others)])))
    return live, local


class PhotoTrainer:
    def __init__(self, backbone: Any, weights: list[Any], photos: list[str], samples: list[Sample],
                 queries: dict[int, torch.Tensor], cfg: Row, log: Path) -> None:
        self.backbone, self.weights, self.photos, self.samples, self.queries = backbone, weights, photos, samples, queries
        self.cfg, self.log, self.size, self.step, self.ooms = cfg, log, cfg["photos"], 0, 0
        # The same prompt as encode_images: one photo, no text, the gallery instruction.
        self.batches = first.QueryBatches(SimpleNamespace(
            _messages=getattr(backbone, "_messages", None), instruction=getattr(backbone, "default_instruction", ""),
            processor=getattr(backbone, "processor", None), max_length=getattr(backbone, "max_length", 0)), cfg["loader_workers"])
        self.total = math.ceil(len(samples) / cfg["batch"]) * cfg["epochs"]
        self.optimizer = torch.optim.AdamW(weights, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"], weight_decay=cfg["decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: rate(step, self.total, cfg["warmup"]))

    def submit(self, rows: list[int], number: int) -> tuple[int, list[Sample], list[Any]]:
        live, local = live_photos([self.samples[n] for n in rows], self.cfg["photos_per_query"], f"{self.cfg['seed']}|{number}")
        shown = [SimpleNamespace(paths=[self.photos[n]]) for n in live]
        return self.size, local, [self.batches.submit(shown[at:at + self.size], [""] * len(shown[at:at + self.size])) for at in range(0, len(shown), self.size)]

    def backward(self, queries: torch.Tensor, samples: list[Sample], ready: list[Any]) -> torch.Tensor:
        """Exact gradient of the whole step: vectors first, then the loss, then one photo batch at a time."""
        inputs = [r.result() for r in ready]
        with torch.no_grad():
            parts = [first.query_vectors(self.backbone, x) for x in inputs]
        photos = torch.cat(parts).requires_grad_()
        values = losses(queries @ photos.T, samples, self.cfg["loss"])
        weight = values.new_tensor([s.weight for s in samples])
        total = values @ values.new_tensor([self.cfg["loss"]["kl_weight"], self.cfg["loss"]["nce_weight"]])
        ((total * weight).sum() / weight.sum()).backward()
        for x, grad in zip(inputs, photos.grad.split([len(p) for p in parts]), strict=True):
            (first.query_vectors(self.backbone, x) * grad).sum().backward()
        return values.detach()

    def gradient(self, rows: list[int], number: int, ready: tuple[int, list[Sample], list[Any]]) -> torch.Tensor:
        while True:
            size, local, inputs = ready if ready[0] == self.size else self.submit(rows, number)
            self.optimizer.zero_grad(set_to_none=True)
            try:
                return self.backward(self.queries[number][rows], local, inputs)
            except torch.cuda.OutOfMemoryError:
                if self.size == 1:
                    raise
                self.ooms, self.size = self.ooms + 1, self.size // 2
            gc.collect()
            torch.cuda.empty_cache()
            print("Out of memory. Photos per forward:", self.size, flush=True)

    def advance(self, rows: list[int], number: int, ready: tuple[int, list[Sample], list[Any]]) -> tuple[torch.Tensor, float]:
        values = self.gradient(rows, number, ready)
        norm = torch.nn.utils.clip_grad_norm_(self.weights, self.cfg["clip"], error_if_nonfinite=True).item()
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return values, norm

    def epoch(self, number: int, deadline: float) -> bool:
        cfg, order = self.cfg, list(range(len(self.samples)))
        random.Random(f"{cfg['seed']}|image|{number}").shuffle(order)
        groups = [order[at:at + cfg["batch"]] for at in range(0, len(order), cfg["batch"])]
        ahead: dict[int, Any] = {}
        seen: dict[str, list[torch.Tensor]] = defaultdict(list)
        started = time.monotonic()
        for n, rows in enumerate(groups):
            if time.monotonic() > deadline:
                return False
            for k in range(n, min(n + 3, len(groups))):
                if k not in ahead:
                    ahead[k] = self.submit(groups[k], number)
            values, norm = self.advance(rows, number, ahead.pop(n))
            for row, value in zip(rows, values, strict=True):
                seen[self.samples[row].source].append(value)
                seen["all"].append(value)
            if self.step % cfg["log_steps"] == 0 or n + 1 == len(groups):
                entry = {"step": self.step, "of": self.total, "epoch": number, "grad_norm": round(norm, 4), "ooms": self.ooms,
                         "s_per_step": round((time.monotonic() - started) / (n + 1), 1),
                         "kl_nce": {k: [round(x, 4) for x in torch.stack(v).mean(0).tolist()] for k, v in sorted(seen.items())}}
                with self.log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(entry, flush=True)
                seen.clear()
        return True


def drawn_photos(samples: list[Sample], photos: list[str], cfg: Row) -> set[str]:
    """Paths of every photo that training encodes with gradients."""
    live = {n for number in range(1, cfg["epochs"] + 1) for n in live_photos(samples, cfg["photos_per_query"], f"{cfg['seed']}|{number}")[0]}
    return {os.path.normpath(photos[n]) for n in live}


def unseen_recall(val: Any, queries: np.ndarray, seen: set[str]) -> Row:
    """Stage 1 recall in a gallery without the trained photos, at the same share of the gallery as Recall@50.

    Training may push down the very photos it saw. PinPoint holds none of them, so such a gain would not carry over.
    """
    gone = torch.tensor([os.path.normpath(p) in seen for p in val.paths], device=val.gallery.device)
    cut = max(1, round(50 * int((~gone).sum()) / len(gone)))
    found = []
    for q, vector in zip(val.queries, torch.as_tensor(queries, device=val.gallery.device), strict=True):
        scores = (val.gallery @ vector).masked_fill(gone, -2.0)
        scores[[val.place[i] for i in q.reference_ids if i in val.place]] = -2.0
        top = set(scores.topk(cut).indices.tolist())
        targets = [val.place[i] for i in val.labels[q.query_id].positive_ids]
        found.append(sum(n in top for n in targets) / len(targets))
    return {"cut": cut, **{g: round(float(np.mean([found[n] for n in val.groups[g]])), 6) for g in ("all", "non_CIRR")}}


def lock(out: Path, best: str) -> str:
    """Copy the chosen epoch with its strength folded into the weights."""
    from safetensors.torch import load_file, save_file

    epoch, strength = best.split("@")[0].removeprefix("image").split("-strength")
    shutil.copytree(out / f"epoch_{epoch}", out / "chosen", dirs_exist_ok=True)
    file = out / "chosen/adapter_model.safetensors"
    save_file({k: v * float(strength) if "lora_B" in k else v for k, v in load_file(file).items()}, file)
    return sha(file)


def run(folders: dict[str, Path], out: Path, scratch: Path, started: float, provenance: Row) -> None:
    from src.data.cirr_dataset import CIRRDataset

    cfg, earlier = settings(), read(folders["query_summary"])
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    summary: Row = {"provenance": provenance, "config": cfg, "valid_for_submission": False, "finished": [], "stage1": {}, "final": {}}

    def done(stage: str) -> None:
        summary["finished"].append(stage)
        summary["minutes"] = round((time.monotonic() - started) / 60, 1)
        save(out / "summary.json", summary)
        print(f"== {stage} at {summary['minutes']} min", flush=True)

    chosen = earlier["verdict"]["best"] if "complete" in earlier["finished"] else None
    if not chosen or chosen.startswith("base@"):
        done("skipped: the first run accepted no query LoRA")
        return
    summary["query_lora"] = {"choice": chosen, "sha256": earlier["chosen_adapter_sha256"]}
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    queries, nearest, gallery_ids, paths = first.load_pack(folders["pack"], folders, scratch, provenance["pack_sha256"])
    place = {i: n for n, i in enumerate(gallery_ids)}
    samples = [make_sample(q, row, place, paths, cfg["queries"]) for q, row in zip(queries, nearest, strict=True)]

    pipe, shared, model, weights, _ = first.load_pipeline(folders, cfg)
    pipe.auditor.register_component("Stage-1 image LoRA", f"{EMBEDDING_MODEL} LoRA", LICENSE, cfg["parameters"], None, "float32")
    summary["parameters"], backbone = pipe.auditor.verify_all(), pipe.backbone
    data = CIRRDataset(folders["base"] / first.VAL, split="val", for_training=False)
    evaluation = folders["v10"] / "eval"
    stored = {r.query_id: r for line in (evaluation / "visual_1212_stage1.jsonl").read_text(encoding="utf-8").splitlines()
              if (r := Stage1Record.from_json(line))}
    val = first.Validation(data, stored, shared["fusion"])
    if set(paths) & {i for q in val.queries for i in (*q.reference_ids, *data.qrels[q.query_id].positive_ids)}:
        raise ValueError("A train photo belongs to a validation query")
    if read(folders["query_vectors"] / "visual_ids.json") != {"gallery": val.ids, "queries": [q.query_id for q in val.queries]}:
        raise ValueError("The stored vectors belong to another validation set")
    val.p_yes = {(r["query_id"], i): p for line in (evaluation / "visual_1212_epoch_1.jsonl").read_text(encoding="utf-8").splitlines()
                 if (r := json.loads(line)) for i, p in r["p_yes"].items()}
    for line in folders["query_scores"].read_text(encoding="utf-8").splitlines():
        query_id, image_id, p = json.loads(line)
        val.p_yes[query_id, image_id] = p

    first.load_adapter(model, folders["query_adapter"], earlier["chosen_adapter_sha256"])
    fixed = first.encode_all("Validation queries", backbone.encode_queries,
                             [(q.reference_paths, q.modification_text) for q in val.queries], cfg["query_batch"])
    train = {number: torch.as_tensor(first.encode_all(f"Train queries {number}", backbone.encode_queries, [
        (s.paths, natural_text(s.text, s.query_id, number, cfg["queries"]["marker_rate"])) for s in samples], cfg["query_batch"]),
        device=backbone.device) for number in range(1, cfg["epochs"] + 1)}
    reset_adapter(model)   # from here on the adapter in memory belongs to the photos

    depth = max(cfg["evaluation"]["depths"])
    val.gallery = torch.as_tensor(np.load(folders["query_vectors"] / "visual_gallery.npy").astype(np.float32), device=backbone.device)
    names = list(dict.fromkeys(p for q in val.queries for p in q.reference_paths))
    vectors = first.encode_all("Validation references", backbone.encode_images, names, cfg["embed_batch"])
    val.references = {p: torch.as_tensor(v, device=backbone.device) for p, v in zip(names, vectors, strict=True)}
    lists = {QUERY: val.search(fixed, depth)}
    summary["stage1"][QUERY], _ = val.measure([r.candidate_ids for r in lists[QUERY]])
    photos = [paths[i] for i in gallery_ids]
    seen = drawn_photos(samples, photos, cfg)
    summary["stage1"][QUERY]["unseen"] = unseen_recall(val, fixed, seen)
    before = earlier["stage1"][chosen.rsplit("@", 1)[0]]["all"]["Recall@50"]
    print("Query LoRA", summary["stage1"][QUERY]["all"], "first run", before, flush=True)
    if abs(summary["stage1"][QUERY]["all"]["Recall@50"] - before) > 0.003:
        raise RuntimeError("The first run is not reproduced")

    trainer = PhotoTrainer(backbone, weights, photos, samples, train, cfg, out / "train.jsonl")
    some = val.paths[:cfg["photos"]]
    with torch.no_grad():
        again = first.query_vectors(backbone, trainer.batches.prepare([SimpleNamespace(paths=[p]) for p in some], [""] * len(some)))
    same = (again * val.gallery[:len(some)]).sum(dim=1).min().item()
    print(f"Photo vectors of the train path against the index: lowest cosine {same:.5f}", flush=True)
    if same < 0.99:
        raise RuntimeError("Training encodes photos differently from the index")
    trial = list(range(cfg["batch"]))
    trainer.gradient(trial, 1, trainer.submit(trial, 1))
    norms = [w.grad.norm().item() for w in weights if w.grad is not None]
    if len(norms) != len(weights) or not all(map(math.isfinite, norms)) or not any(norms):
        raise RuntimeError("The LoRA receives no gradient")
    if any(p.grad is not None for p in backbone.torch_module.visual.parameters()):
        raise RuntimeError("The shared vision encoder must stay frozen")
    trainer.optimizer.zero_grad(set_to_none=True)
    print(f"Train check: peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    done("checks")

    summary["trained_epochs"] = 0
    for number in range(1, cfg["epochs"] + 1):
        first.set_strength(model, 1.0, cfg)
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
        summary[f"adapter_sha256_epoch_{number}"] = first.save_adapter(model, out / f"epoch_{number}")
        for strength in cfg["strengths"]:
            first.set_strength(model, strength, cfg)
            val.encode(backbone, cfg["embed_batch"])
            name = f"image{number}-strength{strength:g}"
            lists[name] = val.search(fixed, depth)
            summary["stage1"][name], _ = val.measure([r.candidate_ids for r in lists[name]])
            summary["stage1"][name]["unseen"] = unseen_recall(val, fixed, seen)
            print(name, "unseen photos", summary["stage1"][name]["unseen"], "against", summary["stage1"][QUERY]["unseen"], flush=True)
            print(name, {g: summary["stage1"][name][g]["Recall@50"] for g in ("all", "non_CIRR", "CIRR", "MERIT", "FashionIQ", "i-CIR")}, flush=True)
        done(f"epoch {number}")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    reference = summary["stage1"][QUERY]
    carried = {k: v for k, v in summary["stage1"].items() if k != QUERY and all(v["unseen"][g] > reference["unseen"][g] for g in ("all", "non_CIRR"))}
    finalists = choose_finalists(reference, carried, cfg["evaluation"]["finalists"])
    summary["finalists"] = finalists
    print("Finalists", finalists or "none: no candidate raises Recall@50 on all queries and outside CIRR, with and without the trained photos", flush=True)
    reranker = first.Reranker(pipe, cfg["scorer"], scratch, out)
    values: dict[str, np.ndarray] = {}
    for name, size in [(k, d) for k in (QUERY, *finalists) for d in sorted(cfg["evaluation"]["depths"])]:
        if not reranker.fill(f"{name}@{size}", val, lists[name], size, started + cfg["stop_minutes"] * 60):
            break
        rankings, key = val.fuse(lists[name], size), f"{name}@{size}"
        summary["final"][key], values[key] = val.measure(rankings)
        save(out / f"ranking_{key}.json", {q.query_id: r for q, r in zip(val.queries, rankings, strict=True)})
        if name != QUERY:
            summary["final"][key]["gain_over"] = {f"{QUERY}@{size}/{g}": paired_gain(
                values[key][val.groups[g]], values[f"{QUERY}@{size}"][val.groups[g]], cfg["evaluation"]["bootstrap"], cfg["seed"])
                for g in ("all", "non_CIRR")}
        print(key, summary["final"][key]["all"], summary["final"][key].get("gain_over"), flush=True)
        done(f"reranked {key}")
    summary["verdict"] = verdict({k: v for k, v in summary["final"].items() if f"{QUERY}@{k.rsplit('@', 1)[1]}" in summary["final"]}, QUERY)
    best = summary["verdict"]["best"]
    if best and not best.startswith(f"{QUERY}@"):
        summary["chosen_adapter_sha256"] = lock(out, best)
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    done("complete")
    print(json.dumps({"verdict": summary["verdict"], "final": {k: v["all"] for k, v in summary["final"].items()}}, indent=1), flush=True)
