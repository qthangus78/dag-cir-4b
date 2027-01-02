"""V11 and V12: one epoch of listwise distillation from Qwen 8B lists of 32 photos. Validation runs later in its own process."""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any
from zipfile import ZipFile

import numpy as np
import psutil
import torch
import yaml

from lora_data import CONFIGS, Guard, Row, read, save, sha
from lora_train import attach, schedule
from lora_v10_plan import TRAIN, images
from lora_v10_train import ListScorer, ListTrainer, teacher_gap, training_mode
from lora_v11_plan import PACK_OF, balance, digest, outcome, settings, shorter
from lora_vision import Cache, Pair
from src.models.shared_qwen import RERANKER_MODEL, RERANKER_REVISION
from src.pipeline.cir_pipeline import AutonomousCIRPipeline

ADAPTER = "epoch_1"
ARCHIVES = ("round1", "supplement", "own")


class LongListScorer(ListScorer):
    """Lists of 32 photos with two references do not fit in memory, so only these recompute their activations."""

    long_forwards: int = 0

    def prepare_checkpointing(self, model: Any) -> None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.switches = [m for m in self.model.language_model.modules() if hasattr(m, "gradient_checkpointing")]
        if not self.switches:
            raise ValueError("The decoder has no gradient checkpointing switch")
        self.recompute(False)

    def recompute(self, active: bool) -> None:
        for module in self.switches:
            module.gradient_checkpointing = active

    def logits(self, batch: dict[str, Any]) -> torch.Tensor:
        active = self.model.training and (self.always or batch["input_ids"].numel() > self.cfg["checkpoint_above"])
        self.recompute(active)
        self.long_forwards += active
        return super().logits(batch)

    always: bool = False


class LongListTrainer(ListTrainer):
    """After running out of memory, V10 switches every forward to recomputation. The scorer owns that switch here."""

    scorer: LongListScorer | None = None

    def checkpointing(self) -> None:
        self.state.checkpointing = True
        if self.scorer is not None:
            self.scorer.always = True

    def shorten(self, total: int) -> None:
        """End the cosine decay earlier without changing the optimizer state."""
        step, base = self.state.step, self.cfg["lr"]
        for group in self.optimizer.param_groups:
            group["initial_lr"], group["lr"] = base, base * schedule(step, self.cfg["warmup"], total)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda n: schedule(n, self.cfg["warmup"], total), last_epoch=step - 1)


def unpack_photos(files: dict[str, list[str]], folders: dict[str, Path], scratch: Path) -> dict[str, str]:
    """Extract only the needed archive members and return one existing file per photo."""
    if any(Path(p).is_absolute() or ".." in Path(p).parts for _, p in files.values()):
        raise ValueError("Invalid photo path")
    roots = {"base": folders["base"]}
    wanted: dict[str, list[str]] = defaultdict(list)
    for root, member in files.values():
        wanted[root].append(member)
    for name in wanted.keys() - {"base"}:
        source = folders[name]
        if source.is_dir():   # Kaggle may show an archive as a folder
            found = {p.name: p for p in source.rglob("*.jpg")}
            roots[name] = source
            files = {i: [r, str(found[m].relative_to(source)) if r == name else m] for i, (r, m) in files.items()}
            continue
        roots[name] = scratch / name
        with ZipFile(source) as archive:
            members = {Path(n).name: n for n in archive.namelist()} if name in ("lasco", "coco") else {}
            chosen = sorted({members.get(Path(m).name, m) for m in wanted[name]})
            archive.extractall(roots[name], chosen)
        if members:
            files = {i: [r, members[Path(m).name] if r == name else m] for i, (r, m) in files.items()}
    paths = {i: str(roots[r] / m) for i, (r, m) in files.items()}
    with ThreadPoolExecutor(32) as pool:
        lost = [i for i, ok in zip(paths, pool.map(os.path.isfile, paths.values()), strict=True) if not ok]
    if lost:
        raise FileNotFoundError(f"{len(lost)} photos are missing, first {lost[:3]}")
    return paths


def load_pack(pack: Path, expected: str, cfg: Row) -> Row:
    Guard.assert_trainable("LoRA V11", pack)
    if sha(pack) != expected:
        raise ValueError("Changed V11 train pack")
    with ZipFile(pack) as archive:
        data = json.loads(archive.read("manifest.json"))
    if data["config"] != cfg or digest(data["epoch"], data["probe"]) != data["schedule"]:
        raise ValueError("The pack was built with another config")
    return data


def run(folders: dict[str, Path], pack: Path, out: Path, scratch: Path, start: float, provenance: Row, version: str = "v11b") -> None:
    cfg = settings(version)
    data = load_pack(pack, provenance["train_pack_sha256"], settings(PACK_OF[version]))
    if sha(folders["own"]) != data["photo_pack_sha256"]:
        raise ValueError("Unexpected embedder photo pack")
    # The base folder itself also holds a marked validation split, so only its train part is checked.
    for path in (*(folders[name] for name in (*ARCHIVES, "lasco")), folders["base"] / TRAIN):
        Guard.assert_trainable("LoRA V11", path)
    paths = unpack_photos(data["files"], folders | {"pack": pack}, scratch / "photos")
    Guard.assert_no_eval_overlap("LoRA V11", {*paths, *(i.split(":", 1)[-1] for i in paths)})
    for path in {os.path.dirname(p): p for p in paths.values()}.values():
        Guard.assert_trainable("LoRA V11", path)
    epoch, held = ([balance(r) for r in data[name]] if cfg.get("balance_labels") else data[name] for name in ("epoch", "probe"))
    print("Photos ready", len(paths), round(time.monotonic() - start), "s", flush=True)

    os.environ["CIR_VISION_RAM_ONLY"] = "1"
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "draw_order.json", dict(epoch=[r["query_id"] for r in epoch], probe=[r["query_id"] for r in held]))
    shared = yaml.safe_load((CONFIGS / "shared_qwen_huy_phuc.yaml").read_bytes())
    if (shared["reranker"]["model_name"], shared["reranker"]["revision"]) != (RERANKER_MODEL, RERANKER_REVISION):
        raise ValueError("V11 starts from the original Qwen reranker")
    pipe = AutonomousCIRPipeline(shared, allow_local_fallback=False)
    model = attach(pipe, cfg)

    steps = [epoch[i:i + cfg["group"]] for i in range(0, len(epoch), cfg["group"])]
    total, planned = len(steps), len(steps)
    identity = dict(schedule=data["schedule"], config=cfg, shared=shared, source=provenance["source_sha256"],
                    pack=provenance["train_pack_sha256"], wheels=provenance["offline_sha256"])
    versions = {name: importlib.metadata.version(name) for name in ("peft", "torch", "transformers", "accelerate", "qwen-vl-utils")}
    gpu = torch.cuda.get_device_properties(0)
    save(out / "run_manifest.json", dict(
        **provenance, identity=identity, python=sys.version, versions=versions, gpu=gpu.name, vram=gpu.total_memory,
        ram=psutil.virtual_memory().total, cpu=os.cpu_count(), compliance_audit=pipe.auditor.to_dict(),
        model_mode=dict(fallback_mode=False, valid_for_submission=False)))

    def pairs_for(row: Row) -> list[Pair]:
        text = pipe.normalizer.normalize(row["text"]).canonical_text
        positive, negative = dict(row["positives"]), dict(row["negatives"])
        references = tuple(paths[i] for i in row["reference_ids"])
        return [Pair((row["query_id"], i), (*references, paths[i]), text, int(i in positive),
                     positive.get(i, negative.get(i, 0.0))) for i in images(row)]

    sources = {row["query_id"]: row["source"] for row in epoch + held}
    teacher = {(row["query_id"], i): logit for row in epoch + held for i, logit in row["listwise"]}
    probe = [[pair for pair in pairs_for(row) if pair.key in teacher] for row in held]
    keys = {path: path for path in paths.values()}
    scorer = LongListScorer(pipe.reranker, cfg, keys)
    scorer.teacher = teacher
    scorer.prepare_checkpointing(model)
    cache = Cache(scratch / "train", cfg, list(keys))
    trainer = LongListTrainer(cfg, model, out, identity, total)
    trainer.scorer, state = scorer, trainer.state
    summary: Row = dict(status="running", valid_for_submission=False, fallback_mode=False, planned_steps=planned,
                        steps=total, step=0, processed=0, teacher_kl={}, level_of_other_photos={})

    def measure(name: str) -> float:
        model.eval()
        summary["level_of_other_photos"][name] = levels = {}
        summary["teacher_kl"][name] = teacher_gap(probe, teacher, sources, scorer, cache, cfg, levels)
        training_mode(model, pipe, scorer)
        summary.update(step=state.step, processed=state.processed)
        save(out / "summary.json", summary)
        print("Held-out teacher KL", name, summary["teacher_kl"][name], "p_yes of other photos", levels, flush=True)
        return summary["teacher_kl"][name]["all"]

    initial = measure("start")
    window: deque[tuple[float, int]] = deque(maxlen=cfg["window"])
    by_source: dict[str, list[torch.Tensor]] = defaultdict(list)
    deadline, train_start = start + cfg["train_minutes"] * 60, time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    batch = [pair for row in steps[0] for pair in pairs_for(row)]
    middle, reserve = None, cfg["reserve_minutes"] * 60
    while state.step < total:
        tick = time.monotonic()
        # Stop at a finished step while there is time to measure and store it. Steps differ, so allow for the slowest one.
        if state.step and tick + max(s for s, _ in window) > deadline - reserve:
            print(f"Time is up after {state.step} of {planned} steps", flush=True)
            break
        upcoming = [pair for row in steps[state.step + 1] for pair in pairs_for(row)] if state.step + 1 < total else []
        scorer.prefetch(batch, upcoming, cache)
        lr = trainer.optimizer.param_groups[0]["lr"]
        for draw, value in trainer.advance(batch, scorer, cache).items():
            by_source[sources[draw]].append(value)
        window.append((time.monotonic() - tick, len(batch)))
        step = state.step
        if step >= cfg["rate_check_step"] and step % cfg["rate_check_step"] == 0 and step < total:
            # Checked again and again: memory pressure can slow the run later. An unfinished epoch would leave no adapter.
            pace = sum(s for s, _ in window) / len(window)
            fits = shorter(total, step, pace, deadline - time.monotonic() - reserve)
            if step < fits < total:
                print(f"Epoch cut from {total} to {fits} of {planned} steps at {pace:.1f} s per step", flush=True)
                total = fits
                trainer.shorten(total)
            summary["steps"] = total
        if step == 1 or step % cfg["log_steps"] == 0 or step == total:
            report = {name: dict(zip(("kl", "positive", "negative"), torch.stack(group).mean(0).tolist()), queries=len(group))
                      for name, group in sorted(by_source.items())}
            seconds, count = map(sum, zip(*window))
            entry = dict(step=step, of=total, processed=state.processed, elapsed=time.monotonic() - start, by_source=report, lr=lr,
                         grad_norm=trainer.grad_norm.item(), pairs_per_s=count / seconds,
                         eta_minutes=(total - step) * seconds / len(window) / 60, ooms=state.ooms, tokens=state.tokens,
                         long_forwards=scorer.long_forwards, always_recompute=scorer.always,
                         allocated=torch.cuda.max_memory_allocated(), rss=psutil.Process().memory_info().rss)
            with (out / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            print(entry, flush=True)
            by_source.clear()
        if step % cfg["save_steps"] == 0 and step < total:
            trainer.snapshot("last")
        if middle is None and math.ceil(total / 2) <= step < total:
            middle = measure("middle")
            if middle > (1 - cfg["min_kl_drop"]) * initial:
                break
        batch = upcoming
    final = measure("end")
    status = outcome(state.step, planned, initial, final, cfg["min_kl_drop"])
    summary.update(status=status, steps=total, step=state.step, processed=state.processed, ooms=state.ooms,
                   train_seconds=time.monotonic() - train_start, peak_allocated=torch.cuda.max_memory_allocated())
    if status == "kl_failed":
        trainer.snapshot("last")
    else:
        trainer.snapshot(ADAPTER)
        summary["adapter_sha256"] = sha(out / ADAPTER / "adapter_model.safetensors")
        summary["config_sha256"] = sha(out / ADAPTER / "adapter_config.json")
    summary["wall_seconds"] = time.monotonic() - start
    save(out / "summary.json", summary)
    print("Training", status, json.dumps(summary), flush=True)
    if status == "kl_failed":   # a failed process keeps the notebook from running validation
        raise SystemExit(f"Teacher KL moved from {initial:.4f} to {final:.4f}. The adapter is not learning from the 8B")
