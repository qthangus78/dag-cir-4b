"""V10: one epoch of listwise distillation from Qwen 8B, then one Visual 1212 pass."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml

from lora_data import CONFIGS, Guard, Row, read, save, sha
from lora_eval import Visual, breakdown, collect, score
from lora_train import Trainer, attach, load_adapter
from lora_v10_plan import TRAIN, VAL, fingerprint, images, load, settings, summarize
from lora_vision import Cache, Pair, Scorer
from src.models.shared_qwen import RERANKER_MODEL, RERANKER_REVISION
from src.pipeline.cir_pipeline import AutonomousCIRPipeline

ADAPTER = "epoch_1"


def pack(units: list[tuple[int, list[int]]], budget: int, limit: int) -> list[list[int]]:
    """Best-fit packing of whole units. A unit larger than the budget gets its own forward."""
    chunks: list[tuple[int, list[int]]] = []
    for width, indices in sorted(units, key=lambda unit: (-unit[0], -len(unit[1]), unit[1])):
        choices = [((w - width) * len(indices), k) for k, (w, chunk) in enumerate(chunks)
                   if len(chunk) + len(indices) <= limit and w * (len(chunk) + len(indices)) <= budget]
        if choices:
            chunks[min(choices)[1]][1].extend(indices)
        else:
            chunks.append((width, list(indices)))
    return [indices for _, indices in chunks]


class ListScorer(Scorer):
    """Keep each teacher list in one forward. Other labelled images are independent and fill spare room."""

    eval_started: float = 0.
    eval_size: int = 0
    completed: int = 0

    def __init__(self, reranker: Any, cfg: Row, keys: dict[str, str]) -> None:
        super().__init__(reranker, cfg, keys)
        self.teacher: dict[tuple[str, str], float] = {}
        self.ahead: dict[str, Future[Any]] = {}
        workers = min(cfg["loader_threads"], os.cpu_count() or 1)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.loader = ThreadPoolExecutor(max_workers=workers)

    def partition(self, pairs: list[Pair], lengths: list[int], budget: int, limit: int) -> Iterator[list[int]]:
        if not self.model.training:
            if self.completed and self.completed % 100 == 0:
                rate = (time.monotonic() - self.eval_started) / self.completed
                print("Evaluation seconds/query", rate, "ETA minutes",
                      (self.eval_size - self.completed) * rate / 60, flush=True)
            self.completed += len({pair.key[0] for pair in pairs})
            yield from super().partition(pairs, lengths, budget, limit)
            return
        units: dict[Any, list[int]] = {}
        for i, pair in enumerate(pairs):
            units.setdefault(pair.key[0] if pair.key in self.teacher else pair.key, []).append(i)
        yield from pack([((max(lengths[i] for i in unit) + 7) // 8 * 8, unit) for unit in units.values()],
                        budget, limit)

    def fetch(self, path: str) -> Any:
        future = self.ahead.pop(path, None)
        return future.result() if future else super().fetch(path)

    def prefetch(self, current: list[Pair], upcoming: list[Pair], cache: Cache) -> None:
        """Decode the next step's images on spare CPU threads while the GPU works on this one."""
        keep = {path for pair in current for path in pair.images}
        self.ahead = {path: future for path, future in self.ahead.items() if path in keep}
        load_image = super().fetch
        for path in dict.fromkeys(path for pair in upcoming for path in pair.images):
            if path not in self.ahead and self.keys[path] not in cache.ram:
                self.ahead[path] = self.loader.submit(load_image, path)


def losses(logits: torch.Tensor, pairs: list[Pair], teacher: dict[tuple[str, str], float], cfg: Row
           ) -> tuple[list[str], torch.Tensor]:
    """Per-query teacher KL and weighted BCE on positives and negatives, in FP32."""
    scores = logits.float()
    draws = list(dict.fromkeys(pair.key[0] for pair in pairs))
    position = {draw: k for k, draw in enumerate(draws)}
    sign = scores.new_tensor([1. if pair.label else -1. for pair in pairs])
    bce = F.softplus(-sign * scores) * scores.new_tensor([pair.weight for pair in pairs])
    bins = torch.as_tensor([2 * position[pair.key[0]] + (0 if pair.label else 1) for pair in pairs],
                           device=scores.device)
    supervised = scores.new_zeros(2 * len(draws)).index_add(0, bins, bce).view(-1, 2)
    lists: dict[str, list[int]] = defaultdict(list)
    for i, pair in enumerate(pairs):
        if pair.key in teacher:
            lists[pair.key[0]].append(i)
    temperature = cfg["kl_temperature"]
    divergence = []
    for draw in draws:
        if draw not in lists:
            divergence.append(scores.new_zeros(()))
            continue
        index = torch.as_tensor(lists[draw], device=scores.device)
        target = scores.new_tensor([teacher[pairs[i].key] for i in lists[draw]])
        divergence.append(F.kl_div(F.log_softmax(scores[index] / temperature, dim=0),
                                   F.log_softmax(target / temperature, dim=0),
                                   reduction="sum", log_target=True) * temperature**2)
    return draws, torch.cat((torch.stack(divergence)[:, None], supervised), dim=1)


def objective(values: torch.Tensor, queries: int, cfg: Row) -> torch.Tensor:
    kl, positive, negative = values.sum(0).unbind()
    return (cfg["kl_weight"] * kl + cfg["bce_weight"] * (positive + negative)) / queries


class ListTrainer(Trainer):
    def backward(self, pairs: list[Pair], scorer: ListScorer, cache: Cache) -> dict[str, torch.Tensor]:
        queries = len({pair.key[0] for pair in pairs})
        stats: dict[str, torch.Tensor] = {}
        listed: set[str] = set()
        count = 0
        for chunk, logits, _, _ in scorer.score(pairs, cache, self.state.tokens, self.state.limit):
            draws, values = losses(logits, chunk, scorer.teacher, self.cfg)
            objective(values, queries, self.cfg).backward()
            whole = {pair.key[0] for pair in chunk if pair.key in scorer.teacher}
            if listed & whole:
                raise ValueError("Teacher list was split between forwards")
            listed |= whole
            count += len(chunk)
            for draw, value in zip(draws, values.detach().unbind(), strict=True):
                stats[draw] = stats[draw] + value if draw in stats else value
        if count != len(pairs) or len(listed) != queries or len(stats) != queries:
            raise ValueError("Lost a training pair")
        self.grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"], error_if_nonfinite=True).detach()
        if not self.state.step and not self.grad_norm.item():
            raise ValueError("Zero initial gradient")
        return stats

    def advance(self, pairs: list[Pair], scorer: ListScorer, cache: Cache) -> dict[str, torch.Tensor]:
        """Take one step. After running out of memory, shrink packing, then recompute activations."""
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                stats = self.backward(pairs, scorer, cache)
                break
            except torch.cuda.OutOfMemoryError:
                self.state.ooms += 1
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            if self.state.checkpointing:
                self.snapshot("last")
                raise RuntimeError("One teacher list does not fit, even with gradient checkpointing")
            if self.state.ooms == 1:
                self.state.tokens //= 2
            else:
                self.checkpointing()
            print("Out of memory. Tokens", self.state.tokens, "checkpointing", self.state.checkpointing, flush=True)
        self.optimizer.step()
        self.scheduler.step()
        self.state.step += 1
        self.state.processed += len(pairs)
        return stats


def training_mode(model: Any, pipe: Any, scorer: ListScorer) -> None:
    model.train()
    pipe.backbone.torch_module.eval()
    scorer.model.visual.eval()


@torch.no_grad()
def teacher_gap(pairs: list[list[Pair]], teacher: dict[tuple[str, str], float], sources: dict[str, str],
                scorer: ListScorer, cache: Cache, cfg: Row, levels: Row | None = None) -> Row:
    """Mean teacher KL on held-out lists, with the adapter in evaluation mode. `levels` receives the mean p_yes of the other photos."""
    scorer.eval_started, scorer.completed, scorer.eval_size = time.monotonic(), 0, len(pairs)
    values: dict[str, list[float]] = defaultdict(list)
    others: dict[str, list[float]] = defaultdict(list)
    for offset in range(0, len(pairs), 8):
        batch = [pair for group in pairs[offset:offset + 8] for pair in group]
        logits = {pair.key: value for chunk, output, _, _ in scorer.score(batch, cache, cfg["tokens"], cfg["max_pairs"])
                  for pair, value in zip(chunk, output.float().cpu().unbind(), strict=True)}
        draws, result = losses(torch.stack([logits[pair.key] for pair in batch]), batch, teacher, cfg)
        for draw, value in zip(draws, result[:, 0].tolist(), strict=True):
            values[sources[draw]].append(value)
            values["all"].append(value)
        for pair in batch:
            if not pair.label:
                others[sources[pair.key[0]]].append(torch.sigmoid(logits[pair.key]).item())
    if levels is not None:
        levels.update({name: round(sum(group) / len(group), 4) for name, group in sorted(others.items())})
    return {name: sum(group) / len(group) for name, group in sorted(values.items())}


def compare(visual: Visual, rows: Row, baseline_path: Path, cfg: Row) -> Row:
    """Compare with CORE epoch 2 on the same shortlist. The project rule selects on all 1212 queries."""
    ids = list(visual.records)
    baseline = collect(baseline_path, ids)
    if any(baseline[i]["stage1"] != rows[i]["stage1"] for i in ids):
        raise ValueError("Baseline used another shortlist")
    cirr = set(visual.groups["CIRR"])
    visual.groups["non_CIRR"] = [i for i in visual.groups["all"] if i not in cirr]
    scores = {name: {model: breakdown(visual, group, data) for model, data in (("v10", rows), ("baseline", baseline))}
              for name, group in visual.groups.items()}
    save(visual.out / "visual_1212_groups.json", scores)

    def overall(group: str, model: str) -> float:
        return scores[group][model]["fusion"]["Overall_Score"]

    return dict(split="Visual 1212 validation", rule="Highest fusion Overall_Score on all 1212 queries",
                winner="v10" if overall("all", "v10") > overall("all", "baseline") else "baseline",
                baseline=cfg["baseline"], overall={group: {model: overall(group, model) for model in ("v10", "baseline")}
                                                   for group in scores})


def run(root: Path, out: Path, scratch: Path, start: float, provenance: Row, resume: Path | None = None) -> None:
    if resume is not None:
        raise ValueError("V10 has no resume path. It fits in one session")
    Guard.assert_trainable("LoRA V10", root / TRAIN)
    overlay = scratch / "overlay.json"
    if sha(overlay) != provenance["sidecar"]:
        raise ValueError("Changed schedule metadata")
    meta, cfg = read(overlay), settings()
    if meta["config"] != cfg:
        raise ValueError("Config differs from the local preflight")
    os.environ["CIR_VISION_RAM_ONLY"] = "1"
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)

    # Hash every mounted image while the models load. Nothing is trained before this check passes.
    background = ThreadPoolExecutor(max_workers=1)
    pixels = background.submit(fingerprint, root, [root / TRAIN, root / VAL])
    baseline = Path(provenance["baseline"])
    shortlist, ranking = baseline / "visual_1212_stage1.jsonl", baseline / "visual_1212_epoch_2.jsonl"
    for path, name in ((shortlist, "shortlist_sha256"), (ranking, "ranking_sha256")):
        if sha(path) != cfg["baseline"][name]:
            raise ValueError(f"Unexpected baseline file {path.name}")
    queries, paths, epoch, held = load(root, Path(provenance["teacher_path"]), Path(provenance["supplement"]), meta, cfg)
    plan = summarize(epoch, held)
    print("Plan", json.dumps(plan), flush=True)
    save(out / "draw_order.json", dict(epoch=[r["query_id"] for r in epoch], probe=[r["query_id"] for r in held]))

    shared = yaml.safe_load((CONFIGS / "shared_qwen_huy_phuc.yaml").read_bytes())
    if (shared["reranker"]["model_name"], shared["reranker"]["revision"]) != (RERANKER_MODEL, RERANKER_REVISION):
        raise ValueError("V10 starts from the original Qwen reranker")
    pipe = AutonomousCIRPipeline(shared, allow_local_fallback=False)
    model = attach(pipe, cfg)
    if pixels.result() != meta["images"]:
        raise ValueError("Mounted images differ from the verified snapshot")
    background.shutdown()

    identity = dict(schedule=meta["schedule"], config=cfg, shared=shared, source=provenance["source_sha256"],
                    data=meta["images"], wheels=provenance["offline_sha256"], sidecar=provenance["sidecar"])
    versions = {name: importlib.metadata.version(name) for name in
                ("peft", "torch", "transformers", "accelerate", "qwen-vl-utils", "torchvision", "pillow")}
    gpu = torch.cuda.get_device_properties(0)
    save(out / "run_manifest.json", dict(
        **provenance, identity=identity, plan=plan, python=sys.version, versions=versions, gpu=gpu.name,
        vram=gpu.total_memory, ram=psutil.virtual_memory().total, cpu=os.cpu_count(),
        compliance_audit=pipe.auditor.to_dict(), model_mode=dict(fallback_mode=False, valid_for_submission=False)))

    def pairs_for(row: Row) -> list[Pair]:
        query = queries[row["query_id"]]
        text = pipe.normalizer.normalize(query.modification_text).canonical_text
        positive, negative = dict(row["positives"]), dict(row["negatives"])
        return [Pair((row["query_id"], i), (*query.reference_paths, paths[i]), text, int(i in positive),
                     positive.get(i, negative.get(i, 0.0))) for i in images(row)]

    steps = [epoch[i:i + cfg["group"]] for i in range(0, len(epoch), cfg["group"])]
    total, total_pairs = len(steps), plan["images"]
    sources = {row["query_id"]: row["source"] for row in epoch + held}
    teacher = {(row["query_id"], i): logit for row in epoch + held for i, logit in row["listwise"]}
    probe = [[pair for pair in pairs_for(row) if pair.key in teacher] for row in held]
    keys = {path: path for row in epoch + held for pair in pairs_for(row) for path in pair.images}
    scorer = ListScorer(pipe.reranker, cfg, keys)
    scorer.teacher = teacher
    cache = Cache(scratch / "train", cfg, list(keys))
    trainer = ListTrainer(cfg, model, out, identity, total)
    state = trainer.state
    summary: Row = dict(training_complete=False, valid_for_submission=False, fallback_mode=False, steps=total,
                        step=0, processed=0, teacher_kl={}, evaluation={})

    def measure(name: str) -> float:
        model.eval()
        summary["teacher_kl"][name] = teacher_gap(probe, teacher, sources, scorer, cache, cfg)
        training_mode(model, pipe, scorer)
        summary.update(step=state.step, processed=state.processed)
        save(out / "summary.json", summary)
        print("Held-out teacher KL", name, summary["teacher_kl"][name], flush=True)
        return summary["teacher_kl"][name]["all"]

    initial = measure("start")
    window: deque[tuple[float, int]] = deque(maxlen=cfg["window"])
    by_source: dict[str, list[torch.Tensor]] = defaultdict(list)
    deadline = start + cfg["train_minutes"] * 60
    train_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    batch = [pair for row in steps[0] for pair in pairs_for(row)]
    while state.step < total:
        tick = time.monotonic()
        if tick > deadline:
            break
        upcoming = [pair for row in steps[state.step + 1] for pair in pairs_for(row)] if state.step + 1 < total else []
        scorer.prefetch(batch, upcoming, cache)
        lr = trainer.optimizer.param_groups[0]["lr"]
        stats = trainer.advance(batch, scorer, cache)
        for draw, value in stats.items():
            by_source[sources[draw]].append(value)
        step = state.step
        if step == 1 or step % cfg["log_steps"] == 0 or step == total:
            report = {name: dict(zip(("kl", "positive", "negative"), torch.stack(group).mean(0).tolist()),
                                 queries=len(group)) for name, group in sorted(by_source.items())}
            window.append((time.monotonic() - tick, len(batch)))
            seconds, count = map(sum, zip(*window))
            entry = dict(step=step, processed=state.processed, elapsed=time.monotonic() - start, by_source=report,
                         lr=lr, grad_norm=trainer.grad_norm.item(), pairs_per_s=count / seconds,
                         eta_minutes=(total_pairs - state.processed) * seconds / count / 60, ooms=state.ooms,
                         tokens=state.tokens, checkpointing=state.checkpointing,
                         allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                         rss=psutil.Process().memory_info().rss, vision_seconds=scorer.seconds)
            with (out / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            print(entry, flush=True)
            by_source.clear()
        else:
            window.append((time.monotonic() - tick, len(batch)))
        if step % cfg["save_steps"] == 0 and step < total:
            trainer.snapshot("last")
        if step == math.ceil(total / 2):
            middle = measure("middle")
            if middle > (1 - cfg["min_kl_drop"]) * initial:
                trainer.snapshot("last")
                summary["stopped"] = f"Teacher KL moved from {initial:.4f} to {middle:.4f}. V10 is not learning from the 8B"
                break
        batch = upcoming
    summary.update(training_complete=state.step == total, step=state.step, processed=state.processed,
                   train_seconds=time.monotonic() - train_start, ooms=state.ooms)
    if not summary["training_complete"]:
        trainer.snapshot("last")
        summary.setdefault("stopped", "Training time limit")
        summary["wall_seconds"] = time.monotonic() - start
        save(out / "summary.json", summary)
        print("Stopped", summary, flush=True)
        return
    if state.processed != total_pairs or any(int(s["step"]) != total for s in trainer.optimizer.state.values()):
        raise ValueError("Incomplete optimizer history")
    trainer.snapshot(ADAPTER)
    summary["adapter_sha256"] = sha(out / ADAPTER / "adapter_model.safetensors")
    measure("end")

    trainer.optimizer.zero_grad(set_to_none=True)
    scorer.ahead.clear()
    del trainer, cache
    gc.collect()
    torch.cuda.empty_cache()
    load_adapter(model, out / ADAPTER, identity)
    model.eval()
    if pipe.fallback_components or any(p.requires_grad and not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid V10 adapter")
    visual = Visual(pipe, root / VAL, out / "eval", scorer, scratch, frozen_shortlist=shortlist)
    rows = score(visual, "visual_1212_epoch_1", list(visual.records), start + cfg["stop_minutes"] * 60, summary)
    if rows is not None:
        summary["selection"] = compare(visual, rows, ranking, cfg)
        save(out / "eval/selection.json", summary["selection"])
    summary["wall_seconds"] = time.monotonic() - start
    save(out / "summary.json", summary)
    print("Finished", json.dumps(summary), flush=True)
