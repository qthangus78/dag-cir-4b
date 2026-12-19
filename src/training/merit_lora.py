"""Pairwise LoRA for the pinned holistic verifier, outside submission inference."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import random
from typing import Any, Callable

from PIL import Image
import torch
from torch.nn import functional as F

from src.data.merit_pairs import MeritQuery
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.reranker import CrossModalReranker
from src.models.shared_qwen import (
    EMBEDDING_PARAMETERS, LICENSE, RERANKER_MODEL, RERANKER_REVISION,
    SHARED_TOKEN_PARAMETERS, SHARED_VISION_PARAMETERS, qwen_device_and_dtype,
)


def pairwise_loss(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """Stable -log(sigmoid(positive - negative)) on raw yes-minus-no logits."""
    return F.softplus(negative.float() - positive.float()).mean()


def training_loss(pos: torch.Tensor, neg: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    objective = cfg.get("loss", "pairwise")
    if objective == "pairwise":
        return pairwise_loss(pos, neg)
    scores = torch.stack((pos, neg)).float()
    labels = torch.stack((torch.ones_like(pos), torch.zeros_like(neg))).float()
    bce = F.binary_cross_entropy_with_logits(scores, labels)
    if objective == "bce":
        return bce
    if objective != "hybrid" or not 0 < cfg["bce_weight"] < 1:
        raise ValueError("Invalid objective or hybrid weight")
    weight = cfg["bce_weight"]
    return weight * bce + (1 - weight) * pairwise_loss(pos, neg)


def attach_lora(model: torch.nn.Module, settings: dict[str, Any]) -> Any:
    from peft import LoraConfig, get_peft_model

    model.requires_grad_(False)
    adapter = get_peft_model(model, LoraConfig(**settings, bias="none"))
    trainable = [name for name, p in adapter.named_parameters() if p.requires_grad]
    if not trainable or any(
        ".language_model.layers." not in name or ".self_attn." not in name or ".lora_" not in name
        for name in trainable
    ):
        raise ValueError("Only decoder attention LoRA parameters may be trainable")
    return adapter


def build_verifier(
    cfg: dict[str, Any], settings: dict[str, Any], checkpoint: Path | None = None,
) -> tuple[CrossModalReranker, Any, dict[str, Any]]:
    from peft import PeftModel

    qwen_device_and_dtype("cuda", cfg["dtype"])
    if (cfg["model_name"], cfg["revision"]) != (RERANKER_MODEL, RERANKER_REVISION):
        raise ValueError("Unexpected verifier revision")
    verifier = CrossModalReranker(
        model_name=RERANKER_MODEL, revision=RERANKER_REVISION, device="cuda",
        dtype=cfg["dtype"], allow_fallback=False, instruction=cfg["instruction"],
        min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"],
    )
    base = verifier.torch_module
    auditor = PipelineComplianceAuditor()
    if auditor.count_pytorch_parameters(base) != cfg["expected_params"]:
        raise ValueError("Unexpected verifier parameter count")
    auditor.register_component("Verifier", RERANKER_MODEL, LICENSE, cfg["expected_params"], base)
    # Reserve the non-shared Stage 1 parameters without loading the retriever for training.
    auditor.register_component(
        "Stage-1 private decoder (reserved)", "Shared Qwen", LICENSE,
        EMBEDDING_PARAMETERS - SHARED_TOKEN_PARAMETERS - SHARED_VISION_PARAMETERS,
    )
    before = {id(p) for p in base.parameters()}
    if checkpoint is None:
        adapter = attach_lora(base, settings)
    else:
        adapter = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False)
    added = torch.nn.ParameterList([p for p in adapter.parameters() if id(p) not in before])
    if not len(added):
        raise ValueError("No LoRA weights found")
    auditor.register_component("Stage-2 LoRA", RERANKER_MODEL, LICENSE, 0, added, "float32")
    return verifier, adapter, auditor.verify_all()


def logits(
    verifier: CrossModalReranker, images: dict[str, bytes], q: MeritQuery, ids: tuple[str, ...],
) -> torch.Tensor:
    from qwen_vl_utils import fetch_image

    def resized(key: str) -> Image.Image:
        item = verifier._image_item(key)
        with Image.open(BytesIO(images[key])) as image:
            item["image"] = image.convert("RGB")
            return fetch_image(item, image_patch_size=16)

    refs = [resized(key) for key in q.references]
    texts, batch = [], []
    for key in ids:
        messages = verifier.build_messages(list(q.references), q.text, key)
        texts.append(verifier._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        ))
        batch.extend([*refs, resized(key)])
    inputs = verifier._processor(
        text=texts, images=batch, padding=True, do_resize=False, return_tensors="pt",
    ).to(verifier.device)
    hidden = verifier._base_model(**inputs, use_cache=False).last_hidden_state[:, -1]
    return hidden.float() @ verifier._score_weight.to(hidden.device)


@torch.no_grad()
def evaluate(
    verifier: CrossModalReranker, adapter: Any, images: dict[str, bytes], dev: list[MeritQuery],
) -> dict[str, float | int]:
    """Macro average so that a query with many judgments has no extra weight."""
    adapter.eval()
    losses, wins, pairs = [], [], 0
    for q in dev:
        ids = q.positives + q.negatives
        scores = torch.cat([logits(verifier, images, q, ids[i:i + 2]) for i in range(0, len(ids), 2)])
        pos, neg = scores[:len(q.positives), None], scores[None, len(q.positives):]
        losses.append(pairwise_loss(pos, neg).item())
        wins.append(((pos > neg).float() + 0.5 * (pos == neg)).mean().item())
        pairs += pos.numel() * neg.numel()
    return {"queries": len(dev), "pairs": pairs, "loss": sum(losses) / len(dev),
            "pair_accuracy": sum(wins) / len(dev)}


def fit(
    verifier: CrossModalReranker, adapter: Any, images: dict[str, bytes],
    train: list[MeritQuery], cfg: dict[str, Any], seed: int,
    on_epoch: Callable[[int, float], None] | None = None,
) -> list[float]:
    """One equally weighted, randomly sampled pair per query per epoch."""
    rng = random.Random(seed)
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    acc = cfg["accumulation"]
    if acc < 1 or cfg["epochs"] < 1:
        raise ValueError("Expected positive accumulation and epochs")
    history = []
    train = list(train)
    for epoch in range(cfg["epochs"]):
        adapter.train()
        verifier._base_model.visual.eval()
        rng.shuffle(train)
        total = 0.0
        for start in range(0, len(train), acc):
            group = train[start:start + acc]
            optimizer.zero_grad(set_to_none=True)
            for q in group:
                # Keep shared queries' pair draws identical across the mixture sweep.
                draw = random.Random(f"{seed}:{epoch}:{q.query_id}") if "cirr_percent" in cfg else rng
                ids = (draw.choice(q.positives), draw.choice(q.negatives))
                pos, neg = logits(verifier, images, q, ids)
                loss = training_loss(pos, neg, cfg)
                (loss / len(group)).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            if start % (acc * 10) == 0:
                print(f"epoch={epoch + 1} queries={start + len(group)} loss={total / (start + len(group)):.5f}",
                      flush=True)
        history.append(total / len(train))
        if on_epoch is not None:
            on_epoch(epoch + 1, history[-1])
    return history
