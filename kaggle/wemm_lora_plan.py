"""Settings, train samples and the decision rule of the WeMM query LoRA. Nothing here needs a GPU."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any

import numpy as np
import torch
import yaml

from embed_lora_plan import Sample, overall, paired_gain
from lora_data import CONFIGS, Row

WEMM_CONFIG, PIPELINE = "wemm_v10.yaml", "shared_qwen_lora_v10_d100.yaml"
PLAIN, TRAINED = ("base", "update"), ("lora", "lora_update")
WEMM_CUT, WEMM_AND_V10, BUDGET = 1_940_577_088, 3_956_665_152, 4_000_000_000   # cut vocabularies, ADR 0027 and CR-03

LAYOUTS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}   # (new instruction, labels before photos)
COUNTS = {2: "two", 3: "three", 4: "four"}


def settings() -> Row:
    return yaml.safe_load((CONFIGS / "wemm_lora.yaml").read_bytes())


def shared() -> Row:
    return yaml.safe_load((CONFIGS / PIPELINE).read_bytes())


def total_parameters(name: str, cfg: Row) -> int:
    """Every weight of the final pipeline for one setting. The run stops when it passes the 4B limit."""
    total = WEMM_AND_V10 + (cfg["lora"]["parameters"] if name in TRAINED else 0)
    if total > BUDGET:
        raise ValueError(f"{name} has {total} parameters, more than {BUDGET}")
    return total


def released_text(text: str) -> str:
    """FashionIQ stores two captions per query. Joined here by one fixed rule, without rewriting them."""
    return " and ".join(part.strip().rstrip(".") for part in text.split(" | "))


def restore_texts(rows: list[Row], texts: dict[str, list[Any]]) -> list[Row]:
    """Give back the [REF1] markers, and the released sentence where a closed model had rewritten it.

    The 8B scored the rewritten sentence, so these queries lose their teacher list and keep only the labels.
    """
    result = []
    for row in rows:
        text, rewritten = texts.get(row["query_id"], (row["text"], False))
        result.append(row | {"text": text, "use_teacher": not rewritten})
    return result


def layout_chat(messages: Callable[[list[str], str, str], list[Row]], paths: list[str], text: str, instruction: str, layout: str, renamed: str) -> list[Row]:
    """The input of one query. Layout A is the plain one, and a query with one photo never changes."""
    named, labelled = LAYOUTS[layout]
    if len(paths) < 2:
        return messages(paths, text, instruction)
    chat = messages(paths, text, renamed.format(count=COUNTS[len(paths)]) if named else instruction)
    if labelled:
        *photos, sentence = chat[0]["content"]
        parts = []
        for n, photo in enumerate(photos, 1):
            parts += [{"type": "text", "text": f"[REF{n}]: "}, photo, {"type": "text", "text": "\n"}]
        chat[0]["content"] = [*parts, sentence]
    return chat


def use_layout(backbone: Any, layout: str, renamed: str) -> None:
    """Every later query input of this backbone, in training and in search, follows one layout."""
    plain = backbone._messages
    backbone._messages = lambda paths, text, instruction: layout_chat(plain, paths, text, instruction, layout, renamed)


def domain_masks(rows: list[Row], place: dict[str, int], domains: dict[str, str]) -> dict[str, torch.Tensor]:
    """Photos that appear in any query of a domain. A photo may belong to more than one."""
    masks = {name: torch.zeros(len(place), dtype=torch.bool) for name in dict.fromkeys(domains.values())}
    for row in rows:
        used = (*row["reference_ids"], *(i for key in ("listwise", "positives", "negatives") for i, _ in row[key]))
        masks[domains[row["source"]]][[place[i] for i in used]] = True
    return masks


def make_sample(row: Row, close: Sequence[int], copies: Collection[int], rank: int, place: dict[str, int], paths: dict[str, str],
                cfg: Row) -> Sample:
    """`close` holds the nearest photos of the original WeMM and `copies` the photos that repeat a target."""
    positives = [place[i] for i, _ in row["positives"]]
    refs = {place[i] for i in row["reference_ids"]}
    negatives = {place[i] for i, _ in row["negatives"]} - set(positives) - set(copies) - refs
    listed = [(place[i], logit) for i, logit in row["listwise"]]
    matches = {n for n, logit in listed if logit >= 0} - negatives   # the 8B says yes: maybe an unlabelled target
    judged = {n for n, _ in listed} if row["use_teacher"] else set()
    hidden = refs | set(positives) | set(copies) | matches | (set(close) - judged - negatives)
    if not positives or refs & set(positives):
        raise ValueError(f"Invalid labels: {row['query_id']}")
    if not row["use_teacher"]:
        listed = []
    teacher = torch.tensor([logit for _, logit in listed], dtype=torch.float32)
    target = torch.tensor([n in set(positives) for n, _ in listed], dtype=torch.bool)
    if len(listed) and target.any():
        teacher[target] = teacher.max()   # a released target is a verified match, so no photo of the list may outrank it
    return Sample(row["query_id"], row["source"], [paths[i] for i in row["reference_ids"]], row["text"],
                  cfg["outside_weight"] if rank > cfg["hidden_depth"] else 1.0, torch.tensor(positives), torch.tensor(sorted(hidden)),
                  torch.tensor(sorted(negatives), dtype=torch.long), torch.zeros(len(negatives)),
                  torch.tensor([n for n, _ in listed], dtype=torch.long), teacher)


def decide(points: dict[str, np.ndarray], clusters: list[str], cfg: Row) -> Row:
    """Highest Overall on all 1,403 queries. A trained LoRA must beat the best setting without it beyond sampling noise."""
    score = {name: float(overall(values)) for name, values in points.items()}
    chosen = max((n for n in PLAIN if n in points), key=score.get)
    report: Row = {"overall": {n: round(v, 6) for n, v in score.items()}, "gain_over_base": {
        n: paired_gain(v, points["base"], cfg["bootstrap"], cfg["seed"], clusters) for n, v in points.items() if n != "base"}}
    trained = [n for n in TRAINED if n in points]
    if trained:
        best = max(trained, key=score.get)
        report["lora_test"] = {"candidate": best, "against": chosen,
                               **paired_gain(points[best], points[chosen], cfg["bootstrap"], cfg["seed"], clusters)}
        if report["lora_test"]["low"] > 0:
            chosen = best
    return report | {"chosen": chosen}
