"""Keep only the token table rows that English text needs.

A row that is kept is not changed, so a sentence whose tokens are all kept gives the same vectors and scores as before.
Other text still works, because every single byte stays in the vocabulary, but it is split into smaller tokens.
"""

from __future__ import annotations

import json
import re
from typing import Any

ENGLISH = re.compile(r"[^\w\n]?(?:[A-Za-z][a-z]*|[A-Z]+|[0-9]+)|'[a-z]{1,2}|\s{1,4}|\s?[^\w\s]{1,3}\n?")
TYPOGRAPHY = frozenset("’‘“”–—…€°×™")
ID_NAMES = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")


def byte_symbols() -> dict[str, int]:
    """The printable symbol that GPT-2 style tokenizers write for every byte."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(others)}


def is_english(token: str, symbols: dict[str, int]) -> bool:
    if any(c not in symbols for c in token):
        return True   # not byte text, so it is a control token
    raw = bytes(symbols[c] for c in token)
    if len(raw) == 1:
        return True
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return all(ord(c) < 128 or c in TYPOGRAPHY for c in text) and ENGLISH.fullmatch(text) is not None


def prune_tokenizer(document: str) -> tuple[str, list[int]]:
    """Return the smaller tokenizer.json and the old ID of every new one. New IDs have no gaps."""
    data = json.loads(document)
    vocabulary, symbols = data["model"]["vocab"], byte_symbols()
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in data["model"]["merges"]]
    parts: dict[str, tuple[str, str]] = {}
    for left, right in merges:
        parts.setdefault(left + right, (left, right))
    keep = {token for token in vocabulary if is_english(token, symbols)}
    waiting = list(keep)
    while waiting:   # a merged token can only be reached through its two parts
        for part in parts.get(waiting.pop(), ()):
            if part not in keep:
                keep.add(part)
                waiting.append(part)
    old = [vocabulary[token] for token in sorted(keep, key=vocabulary.get)]
    data["model"]["vocab"] = {token: n for n, token in enumerate(sorted(keep, key=vocabulary.get))}
    data["model"]["merges"] = [m for m, (a, b) in zip(data["model"]["merges"], merges, strict=True)
                               if a in keep and b in keep and a + b in keep]
    special: dict[str, int] = {}
    for token in data["added_tokens"]:
        if token["content"] not in keep:
            old.append(token["id"])
            token["id"] = len(old) - 1
        else:
            token["id"] = data["model"]["vocab"][token["content"]]
        special[token["content"]] = token["id"]

    def renumber(node: Any) -> None:
        """The post-processor stores the ID of the tokens it adds."""
        if isinstance(node, dict):
            for name, entry in (node.get("special_tokens") or {}).items():
                entry["ids"] = [special[token] for token in entry["tokens"]]
            for value in node.values():
                renumber(value)
        elif isinstance(node, list):
            for value in node:
                renumber(value)

    renumber(data.get("post_processor"))
    return json.dumps(data, ensure_ascii=False), old


def prune_model(model: Any, processor: Any) -> list[int]:
    """Cut the token table of `model` and the tokenizer of `processor` in place. Returns the old ID of every row.

    `model` is the inner Qwen model, with `language_model` and `config`. A tied output head must be bound again.
    """
    import torch
    from tokenizers import Tokenizer

    text, old = prune_tokenizer(processor.tokenizer.backend_tokenizer.to_str())
    smaller = Tokenizer.from_str(text)
    if smaller.get_vocab_size(with_added_tokens=True) != len(old) or max(smaller.get_vocab().values()) != len(old) - 1:
        raise ValueError("The smaller vocabulary has gaps")
    table = model.language_model.embed_tokens
    rows = torch.tensor(old, device=table.weight.device)
    table.weight = torch.nn.Parameter(table.weight.detach()[rows].clone(), requires_grad=False)
    table.num_embeddings, table.padding_idx = len(old), None
    new = {number: n for n, number in enumerate(old)}
    for name in ID_NAMES:
        if getattr(model.config, name, None) is not None:
            setattr(model.config, name, new[getattr(model.config, name)])
        if getattr(processor, name, None) is not None:
            setattr(processor, name, new[getattr(processor, name)])
    model.config.text_config.vocab_size = len(old)
    processor.tokenizer._tokenizer = smaller
    if processor.tokenizer.convert_tokens_to_ids(processor.image_token) != model.config.image_token_id:
        raise ValueError("The image token was not renumbered")
    return old


def changed(old_ids: dict[str, list[int]], new_ids: dict[str, list[int]], rows: list[int]) -> set[str]:
    """Names of the texts that the smaller vocabulary splits differently."""
    return {name for name, ids in new_ids.items() if [rows[i] for i in ids] != old_ids[name]}
