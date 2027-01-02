"""Train a LoRA on the query side of WeMM-Embedding-2B. The photo vectors never change.

It receives train inputs only: no validation pack and no PinPoint path (DR-02).
"""

from __future__ import annotations

from collections import defaultdict, deque
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

import wemm_lora_v2b as v2b
from embed_lora import Trainer, encode_all, query_vectors, set_strength
from embed_lora_plan import Sample as ContrastiveSample, losses, natural_text, rate
from lora_data import Guard, Row, read, save, sha
from lora_v10_plan import TRAIN
from lora_v11_plan import settings as v11_settings, shorter
from lora_v11_train import ARCHIVES, load_pack, unpack_photos
from src.models.backbones import l2_normalize
from vocab_prune import prune_model
from wemm_data import MODEL, check_release
from wemm_lora_plan import WEMM_CONFIG, WEMM_CUT, domain_masks, make_sample, restore_texts, settings, total_parameters, use_layout
from wemm_trial import WeMMBackbone, check_card, parameters

Sample = ContrastiveSample | v2b.WeightedSample


def load_wemm(folder: Path) -> tuple[Any, Row]:
    """The release with the instruction and the cut vocabulary of the final pipeline."""
    import yaml

    from lora_data import CONFIGS

    cfg = yaml.safe_load((CONFIGS / WEMM_CONFIG).read_bytes())
    check_release(folder / MODEL, cfg["embedder"])
    backbone = WeMMBackbone(folder / MODEL, cfg["embedder"])
    if parameters(backbone.torch_module) != cfg["embedder"]["parameters"]:
        raise ValueError("Unexpected WeMM size")
    check_card(backbone, cfg["embedder"]["card"])
    backbone.instruction = cfg["embedder"]["query_instructions"][cfg["wording"]]
    if len(prune_model(backbone.torch_module, backbone.processor)) != cfg["vocabulary"]["embedder"]:
        raise ValueError("Unexpected WeMM vocabulary")
    if parameters(backbone.torch_module) != WEMM_CUT:
        raise ValueError("Unexpected WeMM size after the cut")
    return backbone, cfg


def attach(module: Any, cfg: Row) -> tuple[Any, list[torch.nn.Parameter]]:
    """LoRA on both kinds of decoder layers. The older helper knows only layers with q, k and v projections."""
    from peft import LoraConfig, get_peft_model

    module.requires_grad_(False).eval()
    targets = [name for name, layer in module.named_modules() if name.startswith("language_model.layers.")
               and isinstance(layer, torch.nn.Linear) and name.rsplit(".", 1)[-1] in cfg["projections"]]
    if len(targets) != cfg["modules"]:
        raise ValueError(f"Expected {cfg['modules']} projections, found {len(targets)}")
    model = get_peft_model(module, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], bias="none", lora_dropout=0.0, target_modules=targets))
    weights = []
    for name, weight in module.named_parameters():
        if weight.requires_grad:
            if not name.startswith("language_model.layers.") or ".lora_" not in name:
                raise ValueError(f"Unfrozen weight {name}")
            weight.data = weight.data.float()
            weights.append(weight)
    if len(weights) != 2 * len(targets) or sum(w.numel() for w in weights) != cfg["parameters"]:
        raise ValueError("Wrong adapter size")
    return model.eval(), weights


def save_adapter(model: Any, folder: Path, name: str) -> str:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous().clone() for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    config = model.peft_config["default"]
    config.base_model_name_or_path = name
    config.save_pretrained(folder)
    save_file(state, folder / "adapter_model.safetensors")
    return sha(folder / "adapter_model.safetensors")


class QueryTrainer(Trainer):
    """The query trainer of the Qwen embedder with negatives of one domain, early snapshots and a schedule that fits the clock."""

    def __init__(self, *arguments: Any, masks: dict[str, torch.Tensor], domains: dict[str, str],
                 kept: list[v2b.KeptQuery] | None = None, keep_weight: float = 0.0) -> None:
        super().__init__(*arguments)
        self.blocked = {name: ~mask.to(self.gallery.device) for name, mask in masks.items()}
        self.domains = domains
        self.weighted_bce = "bce_weight" in self.cfg["loss"]
        self.terms = ["kl", *(["bce"] if self.weighted_bce else []), "nce", *(["hard"] if "hard_weight" in self.cfg["loss"] else [])]
        self.kept, self.keep_weight = kept or [], keep_weight
        self.turn: tuple[list[v2b.KeptQuery], int, list[Any]] = [], 0, []   # keep queries of this step, their forward size, their inputs
        self.gaps = torch.zeros(0)
        self.processed = self.teacher_pairs = self.kept_seen = 0

    def values(self, inputs: Any, part: list[Sample]) -> torch.Tensor:
        queries = query_vectors(self.backbone, inputs)
        lines = queries @ self.gallery.T
        blocked = torch.stack([self.blocked[self.domains[s.source]] for s in part])
        if self.weighted_bce:
            return v2b.losses(lines, part, blocked, self.cfg["loss"])
        return losses(lines.masked_fill(blocked, -1e4), part, self.cfg["loss"])

    def backward(self, samples: list[Sample], texts: list[str], ready: list[Any] | None = None) -> torch.Tensor:
        mass, parts, loss = sum(s.weight for s in samples), [], self.cfg["loss"]
        for n, start in enumerate(range(0, len(samples), self.micro)):
            part = samples[start:start + self.micro]
            inputs = ready[n].result() if ready else self.batches.prepare(part, texts[start:start + self.micro])
            values = self.values(inputs, part)
            total = values @ values.new_tensor([loss[f"{k}_weight"] for k in self.terms])
            ((total * values.new_tensor([s.weight for s in part])).sum() / mass).backward()
            parts.append(values.detach())
        self.hold()
        return torch.cat(parts)

    def hold(self) -> None:
        """Add the gradient of the keep term. Only queries without labels pay it, so it never pulls against the teacher on one query."""
        group, size, ready = self.turn
        gaps = []
        for n, start in enumerate(range(0, len(group), self.micro)):
            part = group[start:start + self.micro]
            inputs = ready[n].result() if size == self.micro else self.batches.prepare(part, [s.text for s in part])
            gap = v2b.drift(query_vectors(self.backbone, inputs), part)
            (self.keep_weight * gap.sum() / len(group)).backward()
            gaps.append(gap.detach())
        self.gaps = torch.cat(gaps) if gaps else torch.zeros(0)

    def fit_memory(self, longest: list[Sample]) -> None:
        """One backward pass on the largest inputs, with fewer queries per forward until it fits."""
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                self.backward(longest, [s.text for s in longest])
                return
            except torch.cuda.OutOfMemoryError:
                if self.micro == 1:
                    raise
                self.micro //= 2
            gc.collect()
            torch.cuda.empty_cache()
            print("Out of memory. Queries per forward:", self.micro, flush=True)

    @torch.no_grad()
    def held(self, probe: list[Sample]) -> dict[str, float]:
        """Mean of every loss term on the held-out queries."""
        found = [self.values(self.batches.prepare(part, [s.text for s in part]), part)
                 for part in (probe[at:at + self.micro] for at in range(0, len(probe), self.micro))]
        return dict(zip(self.terms, torch.cat(found).mean(0).tolist(), strict=True))

    def held_kl(self, probe: list[Sample]) -> float:
        return self.held(probe)["kl"]

    @torch.no_grad()
    def moved(self, queries: list[Any]) -> float:
        """Mean 1 - cosine between the current and the original vectors of these queries."""
        return torch.cat([v2b.drift(query_vectors(self.backbone, self.batches.prepare(part, [s.text for s in part])), part)
                          for part in (queries[at:at + self.micro] for at in range(0, len(queries), self.micro))]).mean().item()

    def shorten(self, total: int) -> None:
        """End the cosine decay earlier without touching the optimizer state."""
        self.total = total
        factor = rate(self.step, total, self.cfg["warmup"])
        for group in self.optimizer.param_groups:
            group["initial_lr"], group["lr"] = self.cfg["lr"], self.cfg["lr"] * factor
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda n: rate(n, total, self.cfg["warmup"]), last_epoch=self.step - 1)

    def fit(self, deadline: float, epoch_end: Any) -> bool:
        """Returns whether every planned step ran. `epoch_end` is called after each full epoch but the last."""
        cfg, steps = self.cfg, []
        for number in range(1, cfg["epochs"] + 1):
            order = list(range(len(self.samples)))
            random.Random(f"{cfg['seed']}|{number}").shuffle(order)
            steps += [(number, [self.samples[i] for i in order[at:at + cfg["batch"]]]) for at in range(0, len(order), cfg["batch"])]
        planned = self.total = len(steps)
        texts = [[natural_text(s.text, s.query_id, number, cfg["marker_rate"]) for s in group] for number, group in steps]
        kept = list(self.kept)   # every keep query is read once, spread evenly over the steps
        random.Random(f"{cfg['seed']}|keep").shuffle(kept)
        turns = [kept[n * len(kept) // planned:(n + 1) * len(kept) // planned] for n in range(planned)]
        ahead: dict[int, tuple[int, list[Any], list[Any]]] = {}
        seen: dict[str, list[torch.Tensor]] = defaultdict(list)
        gaps: list[torch.Tensor] = []
        pace: deque[float] = deque(maxlen=50)
        while self.step < self.total:
            n, tick = self.step, time.monotonic()
            if tick > deadline:
                break
            for k in range(n, min(n + 3, self.total)):
                if k not in ahead:
                    group = steps[k][1]
                    ahead[k] = self.micro, [self.batches.submit(group[at:at + self.micro], texts[k][at:at + self.micro])
                                            for at in range(0, len(group), self.micro)], [
                        self.batches.submit(part, [s.text for s in part])
                        for part in (turns[k][at:at + self.micro] for at in range(0, len(turns[k]), self.micro))]
            size, ready, ready_kept = ahead.pop(n)
            group = steps[n][1]
            self.turn = turns[n], size, ready_kept
            values, norm = self.advance(group, texts[n], ready if size == self.micro else None)
            self.processed += len(group)
            if len(self.gaps):
                self.kept_seen += len(self.gaps)
                gaps.append(self.gaps)
            self.teacher_pairs += sum(len(s.listed) for s in group)
            for s, value in zip(group, values, strict=True):
                seen[s.source].append(value)
                seen["all"].append(value)
            pace.append(time.monotonic() - tick)
            if not self.weighted_bce and self.step % cfg["rate_check"] == 0 and self.step < self.total:
                fits = shorter(self.total, self.step, sum(pace) / len(pace), deadline - time.monotonic())
                if fits < self.total:
                    print(f"Training cut from {self.total} to {fits} of {planned} steps", flush=True)
                    self.shorten(fits)
            if self.step % cfg["log_steps"] == 0 or self.step == self.total:
                entry = {"step": self.step, "of": self.total, "epoch": steps[n][0], "grad_norm": round(norm, 4), "ooms": self.ooms,
                         "lr": self.optimizer.param_groups[0]["lr"], "seconds_per_step": round(sum(pace) / len(pace), 2),
                         "queries_seen": self.processed, "teacher_pairs_seen": self.teacher_pairs,
                         "_".join(self.terms):
                             {k: [round(x, 4) for x in torch.stack(v).mean(0).tolist()] for k, v in sorted(seen.items())}}
                if gaps:
                    entry |= {"kept_seen": self.kept_seen, "kept_drift": round(torch.cat(gaps).mean().item(), 4)}
                gaps.clear()
                with self.log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(entry, flush=True)
                seen.clear()
            if self.step % self.per_epoch == 0 and self.step < self.total:
                epoch_end(steps[n][0])
        return self.step == planned


def prepare(rows: list[Row], held: list[Row], backbone: Any, paths: dict[str, str], cfg: Row) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[Sample], list[Sample], Row]:
    """Encode the photos and the original queries once, then build every label from them."""
    train, ids = cfg["train"], sorted(paths)
    place = {i: n for n, i in enumerate(ids)}
    gallery = torch.as_tensor(l2_normalize(encode_all("Train photos", backbone.encode_images, [paths[i] for i in ids], cfg["embed_batch"])),
                              device=backbone.device)
    everything = rows + held
    weighted = "bce_weight" in train["loss"]
    masks = domain_masks(rows if weighted else everything, place, cfg["domains"])
    probe_masks = domain_masks(held, place, cfg["domains"]) if weighted else masks
    asked = [([paths[i] for i in r["reference_ids"]], r["text"]) for r in everything]
    vectors = torch.as_tensor(l2_normalize(encode_all("Train queries, original WeMM", backbone.encode_queries, asked, cfg["embed_batch"])),
                              device=backbone.device)
    samples, ranks = [], defaultdict(list)
    usual: tuple[list[float], list[float]] = [], []   # mean cosine of the correct and of the wrong photos per train query
    for n, (row, vector) in enumerate(zip(everything, vectors, strict=True)):
        line = gallery @ vector
        for found, name in zip(usual, ("positives", "negatives"), strict=True):
            if n < len(rows) and row[name]:
                found.append(float(line[[place[i] for i, _ in row[name]]].mean()))
        active = masks if n < len(rows) else probe_masks
        line[~active[cfg["domains"][row["source"]]].to(line.device)] = -2.0
        line[[place[i] for i in row["reference_ids"]]] = -2.0
        targets = [place[i] for i, _ in row["positives"]]
        rank = int((line > line[targets].max()).sum()) + 1
        ranks[row["source"]].append(rank)
        copies = (gallery[targets] @ gallery.T > train["copy_cosine"]).any(dim=0).nonzero().flatten().tolist()
        contrast = make_sample({"use_teacher": True} | row, line.topk(train["hidden_depth"]).indices.tolist(), copies, rank, place, paths, train)
        samples.append(v2b.make_sample(row, place, paths, contrast.weight, contrast) if weighted else contrast)
        if weighted:
            samples[-1].original = vector
            samples[-1].hard = torch.tensor([place[i] for i in row.get("hard_ids", ())], dtype=torch.long)
    if weighted:
        train["loss"]["sigmoid_bias"] = v2b.sigmoid_bias(*usual, train["loss"]["sigmoid_scale"])
        print("Sigmoid threshold", round(-train["loss"]["sigmoid_bias"] / train["loss"]["sigmoid_scale"], 4),
              "usual cosine of correct and wrong photos", [round(float(np.median(v)), 4) for v in usual], flush=True)
    report = {s: {"queries": len(v), **{f"R@{k}": round(float(np.mean(np.array(v) <= k)), 4) for k in (10, 50, 100)}} for s, v in sorted(ranks.items())}
    probe = samples[len(rows):]
    return gallery, masks, samples[:len(rows)], probe if weighted else [s for s in probe if len(s.listed)], report


def prepare_kept(rows: list[Row], backbone: Any, paths: dict[str, str], cfg: Row) -> list[v2b.KeptQuery]:
    """The original WeMM encodes the keep queries before the LoRA exists."""
    asked = [([paths[i] for i in r["reference_ids"]], r["text"]) for r in rows]
    vectors = torch.as_tensor(l2_normalize(encode_all("Keep queries, original WeMM", backbone.encode_queries, asked, cfg["embed_batch"])),
                              device=backbone.device)
    return [v2b.KeptQuery(r["query_id"], r["source"], photos, text, vector) for r, (photos, text), vector in zip(rows, asked, vectors, strict=True)]


def run(folders: dict[str, Path], pack: Path, texts: Path, out: Path, scratch: Path, start: float, provenance: Row) -> None:
    cfg = settings()
    variant = provenance.get("variant", "v1")
    full = variant in v2b.VARIANTS   # every teacher score must be seen, or nothing is saved
    if variant != "v1" and not full:
        raise ValueError(f"Unknown WeMM variant: {variant}")
    layout = "A"
    if full:
        cfg[variant] = v2b.settings(variant)
        cfg["train"]["loss"] = cfg[variant]["loss"]
        cfg["train"]["epochs"] = cfg[variant].get("epochs", cfg["train"]["epochs"])
        layout = cfg[variant].get("layout", "A")
    total_parameters("lora", cfg)
    train = cfg["train"] | {"seed": cfg["seed"]}
    Guard.assert_trainable("WeMM query LoRA", pack)
    data = load_pack(pack, provenance["train_pack_sha256"], v11_settings(v2b.VARIANTS.get(variant, "v11b")))
    for path in (*(folders[name] for name in (*ARCHIVES, "lasco")), folders["base"] / TRAIN, texts):
        Guard.assert_trainable("WeMM query LoRA", path)
    if sha(folders["own"]) != data["photo_pack_sha256"] or sha(texts) != provenance["texts_sha256"]:
        raise ValueError("Unexpected train inputs")
    held_near: list[Row] = []
    keep = cfg[variant].get("keep") if full else None
    if keep:   # checked before the photos are unpacked
        Guard.assert_trainable("WeMM query LoRA", folders["keep"])
        if sha(folders["keep"]) != provenance["keep_sha256"]:
            raise ValueError("Unexpected keep queries")
        held_near = v2b.check_kept(read(folders["keep"]), data, keep)
    hard = cfg[variant].get("hard") if full else None
    if hard:
        Guard.assert_trainable("WeMM query LoRA", folders["hard"])
        if sha(folders["hard"]) != provenance["hard_sha256"]:
            raise ValueError("Unexpected photos for the ranking loss")
        chosen = read(folders["hard"])
    paths = unpack_photos(data["files"], folders | {"pack": pack}, scratch / "photos")
    Guard.assert_no_eval_overlap("WeMM query LoRA", {*paths, *(i.split(":", 1)[-1] for i in paths)})
    for path in {os.path.dirname(p): p for p in paths.values()}.values():
        Guard.assert_trainable("WeMM query LoRA", path)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    original = read(texts)
    coverage = {}
    if full:
        rows, held, coverage = v2b.prepare_data(data, original, cfg[variant])
        print("Teacher coverage", coverage, flush=True)
        if hard:
            if chosen["schedule"] != data["schedule"]:
                raise ValueError("The photos for the ranking loss belong to another pack")
            rows, held = v2b.attach_hard(rows, chosen["epoch"]), v2b.attach_hard(held, chosen["probe"])
            counts = dict(queries=sum(bool(r["hard_ids"]) for r in rows), pairs=sum(len(r["hard_ids"]) for r in rows))
            if counts != hard["expected"]:
                raise ValueError(f"Other photos for the ranking loss: {counts}")
    else:
        rows, held = restore_texts(data["epoch"], original), restore_texts(data["probe"], original)

    backbone, _ = load_wemm(folders["wemm"])
    use_layout(backbone, layout, cfg["wording_test"]["instruction"])
    gallery, masks, samples, probe, ranks = prepare(rows, held, backbone, paths, cfg)
    print("Original WeMM on the train queries", json.dumps(ranks), flush=True)
    kept = prepare_kept(held_near, backbone, paths, cfg) if keep else []
    before = v2b.hard_report(samples, gallery, hard["margin"], hard["top"]) if hard else {}
    if hard:
        print("Ranking loss with the original WeMM", json.dumps(before), flush=True)
        if not before.get("all", {}).get("active"):
            raise RuntimeError("The ranking loss is never active")
    model, weights = attach(backbone.torch_module, cfg["lora"])
    set_strength(model, 1.0, cfg["lora"])
    summary: Row = dict(provenance=provenance, variant=variant, layout=layout, coverage=coverage, config=cfg, original_ranks=ranks, probe=len(probe), adapters={}, held_kl={},
                        status="running", valid_for_submission=False, fallback_mode=False)
    # V2-D trains one adapter per keep weight. Every one starts from the same weights and reads the same batches.
    # V3 trains one per weight of the ranking loss, all with the keep weight of V2-D.
    plan = [(f"keep_{w:g}", w, train) for w in keep["weights"]] if keep else [("final", 0.0, train)]
    if hard:
        summary["ranking_before"] = before
        plan = [(f"hard_{w:g}", keep["weights"][0], train | {"loss": train["loss"] | dict(hard_weight=w, hard_margin=hard["margin"], hard_top=hard["top"])})
                for w in hard["weights"]]
    untouched = [w.detach().clone() for w in weights]
    whole, ooms = True, 0
    for number, (last, keep_weight, recipe) in enumerate(plan):
        with torch.no_grad():
            for weight, first in zip(weights, untouched, strict=True):
                weight.copy_(first)
        log = out / (f"train_{last}.jsonl" if keep else "train.jsonl")
        trainer = QueryTrainer(backbone, model, weights, gallery, samples, recipe, log, masks=masks, domains=cfg["domains"], kept=kept, keep_weight=keep_weight)

        # The largest inputs first: a failure here costs minutes, not the session.
        trainer.fit_memory(sorted(samples, key=lambda s: (-len(s.paths), -len(s.text)))[:train["micro"]])
        norms = [w.grad.norm().item() if w.grad is not None else 0.0 for w in weights]
        if not all(map(math.isfinite, norms)) or not any(norms):
            raise RuntimeError("The LoRA receives no gradient")
        trainer.optimizer.zero_grad(set_to_none=True)

        def measure(name: str) -> None:
            terms = trainer.held(probe)
            summary["held_kl"][name] = terms["kl"]
            if hard:
                summary.setdefault("held_ranking", {})[name] = terms["hard"]
            if keep:   # the held-out queries have labels in their domain, the first keep queries are the ones the term holds
                summary.setdefault("drift", {})[name] = {"held_out": trainer.moved(probe), "kept": trainer.moved(kept[:len(probe)])}

        def record_progress() -> None:
            summary.update(step=trainer.step, steps=trainer.total, minutes=round((time.monotonic() - start) / 60, 1),
                           queries_seen=trainer.processed, teacher_pairs_seen=trainer.teacher_pairs, kept_seen=trainer.kept_seen)

        def snapshot(name: str) -> None:
            measure(name)
            summary["adapters"][name] = save_adapter(model, out / name, backbone.model_name)
            record_progress()
            save(out / "summary.json", summary)
            print("Saved", name, summary["held_kl"], summary.get("drift", ""), flush=True)

        if not number:
            measure("start")
            if keep and max(summary["drift"]["start"].values()) > cfg[variant]["max_start_drift"]:
                raise RuntimeError(f"The untrained LoRA does not reproduce the original queries: {summary['drift']}")
            print("Held-out KL at the start", summary["held_kl"], f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        whole = trainer.fit(start + 60 * cfg["train_minutes"], lambda epoch: snapshot(f"epoch_{epoch}"))
        ooms += trainer.ooms
        if full:
            expected = coverage["epoch"]
            if (not whole or trainer.processed != train["epochs"] * expected["queries"]
                    or trainer.teacher_pairs != train["epochs"] * expected["teacher_pairs"] or trainer.kept_seen != len(kept)):
                record_progress()
                summary["status"] = "incomplete"
                save(out / "summary.json", summary)
                raise RuntimeError("Incomplete teacher coverage. No final checkpoint.")
        snapshot(last)
    learned = min(v for k, v in summary["held_kl"].items() if k != "start") <= (1 - train["min_kl_drop"]) * summary["held_kl"]["start"]
    summary.update(status=("complete" if whole else "time_truncated") if learned else "kl_failed", ooms=ooms,
                   peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    save(out / "summary.json", summary)
    print("Training", summary["status"], flush=True)
