"""Shared decoder LoRA setup, optimizer state and adapter checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
import torch

from lora_data import read, save, sha


def attach(pipe: Any, cfg: dict[str, Any]) -> Any:
    from peft import LoraConfig, get_peft_model

    lm = pipe.reranker.torch_module
    pipe.backbone.torch_module.requires_grad_(False).eval()
    lm.requires_grad_(False)
    lm.set_attn_implementation("sdpa")
    targets = [name for name, layer in lm.named_modules()
               if name.startswith("model.language_model.layers.") and isinstance(layer, torch.nn.Linear)
               and name.split(".")[-1] in cfg["projections"]]
    if len(targets) != 196 or len(lm.model.language_model.layers) != 28:
        raise ValueError("Unexpected decoder projections")
    model = get_peft_model(lm, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], bias="none",
                                        lora_dropout=cfg["dropout"], target_modules=targets))
    weights = []
    for name, param in lm.named_parameters():
        if param.requires_grad:
            if not name.startswith("model.language_model.layers.") or ".lora_" not in name:
                raise ValueError(f"Unfrozen weight {name}")
            param.data = param.data.float()
            weights.append(param)
    expected = {16: 17_432_576, 32: 34_865_152}[cfg["rank"]]
    if len(weights) != 392 or sum(p.numel() for p in weights) != expected:
        raise ValueError("Wrong adapter count")
    pipe.auditor.register_component("Stage-2 decoder LoRA", pipe.reranker.model_name + " LoRA",
                                    pipe.cfg["reranker"].get("model_license", "Apache-2.0"),
                                    expected, torch.nn.ParameterList(weights), "float32")
    unique = {id(p): p.numel() for m in (lm, pipe.backbone.torch_module) for p in m.parameters()}
    if not sum(unique.values()) == pipe.auditor.total_parameters == 3_536_942_080 + expected or pipe.fallback_components:
        raise ValueError("Live parameter audit mismatch")
    print(pipe.auditor.to_markdown_table(), flush=True)
    return model


def rng() -> dict[str, Any]:
    name, keys, *tail = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), *tail),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def schedule(n: int, warmup: int, total: int) -> float:
    if n < warmup:
        return (n + 1) / warmup
    return (1 + math.cos(math.pi * (n - warmup) / (total - warmup))) / 2


@dataclass(slots=True)
class State:
    step: int
    tokens: int
    limit: int
    processed: int = 0
    ooms: int = 0
    checkpointing: bool = False
    trial_rate: float = 0.0


def verify(path: Path, identity: dict[str, Any]) -> None:
    meta = read(path / "state.json")
    if meta["identity"] != identity or any(sha(path / file) != digest for file, digest in meta["files"].items()):
        raise ValueError(f"Checkpoint mismatch {path}")


def load_adapter(model: Any, path: Path, identity: dict[str, Any]) -> None:
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    verify(path, identity)
    weights = load_file(path / "adapter_model.safetensors")
    if weights.keys() != get_peft_model_state_dict(model, save_embedding_layers=False).keys():
        raise ValueError("Wrong LoRA layers")
    set_peft_model_state_dict(model, weights)
    current = get_peft_model_state_dict(model, save_embedding_layers=False)
    if any(not torch.equal(current[name].cpu(), w) for name, w in weights.items()):
        raise ValueError("Adapter round trip failed")


class Trainer:
    def __init__(self, cfg: dict[str, Any], model: Any, out: Path, identity: dict[str, Any], total: int) -> None:
        self.cfg, self.model, self.out, self.identity = cfg, model, out, identity
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], betas=tuple(cfg["betas"]),
            eps=cfg["eps"], weight_decay=cfg["decay"], fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: schedule(step, cfg["warmup"], total))
        self.state = State(0, cfg["tokens"], cfg["max_pairs"])

    def snapshot(self, name: str, scores: dict[str, Any] | None = None) -> None:
        temp = self.out / ("pending_" + name)
        temp.mkdir(exist_ok=True)
        self.model.save_pretrained(temp, save_embedding_layers=False, safe_serialization=True)
        if name == "last":
            torch.save(dict(rng=rng(), optimizer=self.optimizer.state_dict(),
                            scheduler=self.scheduler.state_dict()), temp / "resume.pt")
        files = {p.name: sha(p) for p in temp.iterdir() if p.is_file() and p.name != "state.json"}
        save(temp / "state.json", dict(state=asdict(self.state), identity=self.identity,
                                       files=files, scores=scores, valid_for_submission=False))
        verify(temp, self.identity)
        dest = self.out / name
        if dest.exists():
            if name == "last":
                previous = self.out / "previous"
                if previous.exists():
                    shutil.rmtree(previous)
                dest.rename(previous)
            else:
                shutil.rmtree(dest)
        temp.rename(dest)

    def resume(self, path: Path) -> None:
        load_adapter(self.model, path, self.identity)
        payload = torch.load(path / "resume.pt", weights_only=True, map_location="cpu")
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.state = State(**read(path / "state.json")["state"])
        if self.state.checkpointing:
            self.checkpointing()
        restore(payload["rng"])

    def checkpointing(self) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.state.checkpointing = True
