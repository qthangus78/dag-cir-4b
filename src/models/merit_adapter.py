"""Inference-only MERIT LoRA for the private decoder of the shared Qwen verifier."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from src.models.param_auditor import PipelineComplianceAuditor
from src.models.shared_qwen import LICENSE, RERANKER_MODEL, RERANKER_REVISION


def read_adapter(folder: Path) -> tuple[dict[str, Any], bytes, dict[str, str]]:
    """Read local files once so the recorded digests identify the actual weights."""
    config = (folder / "adapter_config.json").read_bytes()
    settings = json.loads(config)
    if (settings.get("base_model_name_or_path") != RERANKER_MODEL
            or settings.get("revision") not in (None, RERANKER_REVISION)
            or settings.get("peft_type") != "LORA"
            or settings.get("target_modules") != r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
            or settings.get("bias") != "none" or settings.get("modules_to_save")
            or settings.get("lora_bias") or settings.get("layer_replication")
            or settings.get("target_parameters") or settings.get("trainable_token_indices")
            or settings.get("alora_invocation_tokens") or settings.get("use_qalora")
            or settings.get("use_dora") or settings.get("use_rslora")
            or settings.get("rank_pattern") or settings.get("alpha_pattern")
            or not isinstance(settings.get("r"), int) or settings["r"] <= 0
            or not math.isfinite(settings.get("lora_alpha", 0)) or settings.get("lora_alpha", 0) <= 0
            or not 0 <= settings.get("lora_dropout", -1) < 1):
        raise ValueError("Expected a MERIT Qwen3-VL-Reranker-2B q_proj/v_proj LoRA adapter.")
    weights = (folder / "adapter_model.safetensors").read_bytes()
    return settings, weights, {
        "path": str(folder), "adapter_config_sha256": sha256(config).hexdigest(),
        "adapter_model_sha256": sha256(weights).hexdigest(),
    }


def load_adapter(base: Any, auditor: PipelineComplianceAuditor, settings: dict[str, Any], weights: bytes) -> Any:
    """Inject only decoder LoRA layers after the shared base was counted and bound."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load

    state = load(weights)
    before = {id(p) for p in base.parameters()}
    config = LoraConfig(inference_mode=True, r=settings["r"], lora_alpha=settings["lora_alpha"],
                        lora_dropout=settings["lora_dropout"], target_modules=settings["target_modules"])
    model = get_peft_model(base, config)
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if not expected or state.keys() != expected.keys():
        raise ValueError("Missing or unexpected MERIT LoRA weights.")
    for key, tensor in state.items():
        if tensor.shape != expected[key].shape or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid MERIT LoRA tensor: {key}")
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError("Incomplete MERIT LoRA load.")
    model.requires_grad_(False).eval()
    added = torch.nn.ParameterList([p for p in model.parameters() if id(p) not in before])
    if not added or sum(p.numel() for p in added) != sum(t.numel() for t in state.values()):
        raise ValueError("Unexpected LoRA parameter count.")
    auditor.register_component("Stage-2 LoRA", RERANKER_MODEL, LICENSE, 0, added,
                               str(added[0].dtype).removeprefix("torch."))
    return model
