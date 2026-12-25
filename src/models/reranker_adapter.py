"""Frozen LoRA adapter of the Stage-2 reranker, pinned by the SHA-256 of its two files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

WEIGHTS = "adapter_model.safetensors"
SETTINGS = "adapter_config.json"


def attach_reranker_adapter(lm: Any, spec: dict[str, Any], model_name: str) -> Any:
    """Add the adapter to `lm` in place and return its parameters for the budget audit.

    `spec` is `reranker.adapter` of the config: `path`, `sha256`, `config_sha256` and
    `parameters`.
    Everything that can be checked on the files is checked before `lm` changes.
    """
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    folder = Path(spec["path"])
    # The settings hold the LoRA scale, so they change the scores as much as the weights do.
    for name, expected in ((WEIGHTS, spec["sha256"]), (SETTINGS, spec["config_sha256"])):
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{folder / name} has SHA-256 {digest}, expected {expected}")
    trained_on = json.loads((folder / SETTINGS).read_text(encoding="utf-8"))["base_model_name_or_path"]
    if trained_on != model_name:
        raise ValueError(f"The adapter was trained on {trained_on}, not on {model_name}")
    saved = load_file(folder / WEIGHTS)
    if sum(tensor.numel() for tensor in saved.values()) != int(spec["parameters"]):
        raise ValueError(f"The adapter does not hold the {spec['parameters']} parameters of the config")

    original = {id(parameter) for parameter in lm.parameters()}
    model = PeftModel.from_pretrained(lm, str(folder), torch_device=str(next(lm.parameters()).device)).eval()
    # PEFT only warns about missing or unused tensors.
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if loaded.keys() != saved.keys() or any(not torch.equal(loaded[key].cpu(), saved[key]) for key in saved):
        raise ValueError("The adapter tensors do not match the layers of the reranker")
    added = {name: p for name, p in lm.named_parameters() if id(p) not in original}
    # The vision tower and the token embedding also serve Stage 1, so they must stay untouched.
    if len(added) != len(saved) or any(
        not name.startswith("model.language_model.layers.") or ".lora_" not in name for name in added
    ):
        raise ValueError("The adapter may only change the decoder layers of the reranker")
    return torch.nn.ParameterList(added.values())
