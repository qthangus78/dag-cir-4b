"""WeMM V2-B, V2-C, V2-D and V3. Full teacher lists of one pack, weighted sigmoid BCE on labelled photos, and a light InfoNCE over the train gallery.

V3 adds a ranking loss on the checked wrong photos that the current model ranks highest.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from embed_lora_plan import Sample, info_nce
from lora_data import CONFIGS, Guard, Row


@dataclass(slots=True)
class WeightedSample:
    query_id: str
    source: str
    paths: list[str]
    text: str
    weight: float
    listed: torch.Tensor
    teacher: torch.Tensor
    labelled: torch.Tensor
    signs: torch.Tensor
    weights: torch.Tensor
    contrast: Sample | None = None   # positives and hidden photos of the InfoNCE term, as in V1
    original: torch.Tensor | None = None   # the query vector of the original WeMM, to measure how far the LoRA moves it
    hard: torch.Tensor | None = None       # V3: the checked wrong photos that the ranking loss may use


@dataclass(slots=True)
class KeptQuery:
    """A query of the keep term of V2-D. It carries no label and no teacher score."""

    query_id: str
    source: str
    paths: list[str]
    text: str
    original: torch.Tensor


VARIANTS = {"v2b": "v11b", "v2c": "v11c", "v2d": "v11c", "v3": "v11c"}   # the train pack of each variant


def _notebook_v3_config() -> bytes:
    notebook = CONFIGS.parent / "outputs/wemm_lora_v3/bao_notebook/cs419-wemm-query-lora-v3.ipynb"
    if not notebook.is_file():
        raise FileNotFoundError(f"The retired V3 experiment requires its original notebook at {notebook}")
    cells = json.loads(notebook.read_bytes())["cells"]
    source = next(("".join(c["source"]) for c in cells if c.get("id") == "source"), "")
    match = re.search(r"^archive = base64\.b64decode\('([A-Za-z0-9+/=]+)'", source, re.MULTILINE)
    if not match:
        raise ValueError("Missing source bundle in the V3 notebook")
    with ZipFile(BytesIO(base64.b64decode(match[1], validate=True))) as bundle:
        return bundle.read("configs/wemm_lora_v3.yaml")


def v3_config() -> bytes:
    """Verify the V3 settings bundled on Kaggle or read from the saved notebook locally."""
    path = CONFIGS / "wemm_lora_v3.yaml"
    raw = path.read_bytes() if path.is_file() else _notebook_v3_config()
    data = raw.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != "5a806ad4f34bc9f41ad1ef2e5e20628e6096e8122fadb92278256cc974e43806":
        raise ValueError("V3 configuration differs from the original run")
    return data


def settings(variant: str = "v2b") -> Row:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    path = CONFIGS / ("wemm_lora_v2b.yaml" if variant == "v2b" else "wemm_lora_v2d.yaml")
    if variant == "v2b" and not path.is_file():
        raise FileNotFoundError(
            "WeMM V2-B is retired. Its original config is embedded in the saved V2-B notebook."
        )
    cfg = yaml.safe_load(path.read_bytes())
    if variant == "v2c":
        # V2-C inherits the epoch count from V1 and predates the V2-D keep and strength rules.
        cfg = {key: cfg[key] for key in ("loss", "layout", "validation_queries", "schedule", "expected")}
    if variant == "v3":
        cfg |= yaml.safe_load(v3_config())
        cfg["keep"] = cfg["keep"] | {"weights": cfg.pop("keep_weights")}
    hard = cfg.get("hard", {})
    for key, value in (*cfg["loss"].items(), *(("keep", w) for w in cfg.get("keep", {}).get("weights", ())),
                       *(("hard", w) for w in hard.get("weights", ())), *((k, hard[k]) for k in ("margin", "top") if hard)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid V2-B loss setting: {key}")
    return cfg


def sigmoid_bias(positive: list[float], negative: list[float], scale: float) -> float:
    """Put the threshold of the BCE halfway between the usual cosine of a correct and of a wrong train photo.

    One value per train query, measured with the original WeMM. A fixed threshold may lie above most wrong photos already,
    and then they are hardly pushed away.
    """
    middle = (float(np.median(positive)) + float(np.median(negative))) / 2
    if not math.isfinite(middle):
        raise ValueError("No threshold for the sigmoid")
    return -scale * middle


def make_sample(row: Row, place: dict[str, int], paths: dict[str, str], weight: float, contrast: Sample | None = None) -> WeightedSample:
    """Keep every listed photo and score. The pack has already lifted the correct photos."""
    listed, positive, negative = row["listwise"], row["positives"], row["negatives"]
    labels = positive + negative
    refs = row["reference_ids"]
    if (len(listed) < 2 or not positive or not refs or not row["text"].strip()
            or len(dict(listed)) != len(listed) or len(dict(labels)) != len(labels)
            or set(refs).intersection(dict(listed + labels))
            or any(not math.isfinite(v) for _, v in listed)
            or any(not math.isfinite(w) or w <= 0 for _, w in labels)
            or contrast is not None and contrast.positives.tolist() != [place[i] for i, _ in positive]):
        raise ValueError(f"Invalid V2-B teacher list or labels: {row['query_id']}")
    return WeightedSample(
        row["query_id"], row["source"], [paths[i] for i in refs], row["text"], weight,
        torch.tensor([place[i] for i, _ in listed]), torch.tensor([v for _, v in listed], dtype=torch.float32),
        torch.tensor([place[i] for i, _ in labels]), torch.tensor([1.] * len(positive) + [-1.] * len(negative)),
        torch.tensor([w for _, w in labels], dtype=torch.float32), contrast,
    )


def losses(cosine: torch.Tensor, samples: list[WeightedSample], blocked: torch.Tensor, cfg: Row) -> torch.Tensor:
    """Return KL, BCE and InfoNCE per query. The pack already distributes the negative mass by source.

    KL and BCE read only the photos named for the query. InfoNCE reads the whole gallery except `blocked` (other domains)
    and the hidden photos: close ones without an 8B score may be correct, so they are never negatives. Its correct photos
    carry the label weights of the pack, as in the BCE.
    """
    result = []
    for line, sample, other in zip(cosine.float(), samples, blocked, strict=True):
        student = line[sample.listed.to(line.device)] / cfg["kl_temperature"]
        teacher = sample.teacher.to(line.device) / cfg["teacher_temperature"]
        kl = F.kl_div(student.log_softmax(0), teacher.log_softmax(0), log_target=True, reduction="sum")
        logits = line[sample.labelled.to(line.device)] * cfg["sigmoid_scale"] + cfg["sigmoid_bias"]
        bce = (F.softplus(-sample.signs.to(line.device) * logits) * sample.weights.to(line.device)).sum()
        nce = info_nce(line.masked_fill(other, -1e4), sample.contrast, cfg["nce_temperature"], sample.weights[sample.signs > 0])
        terms = [kl, bce, nce]
        if "hard_weight" in cfg:
            terms.append(hard_ranking(line, sample, cfg["hard_margin"], cfg["hard_top"]))
        result.append(torch.stack(terms))
    return torch.stack(result)


def hard_ranking(line: torch.Tensor, sample: WeightedSample, margin: float, top: int) -> torch.Tensor:
    """Mean of max(0, margin + s_negative - s_positive) over the `top` checked wrong photos with the highest cosine right now.

    The correct photos count by their label weight. A query without a checked wrong photo has no loss.
    """
    if sample.hard is None or not len(sample.hard):
        return line.new_zeros(())
    correct = (sample.signs > 0).nonzero().flatten()
    weights = sample.weights[correct].to(line.device)
    wrong = line[sample.hard.to(line.device)].topk(min(top, len(sample.hard))).values
    gaps = F.relu(margin + wrong[None] - line[sample.labelled[correct].to(line.device)][:, None])
    return (gaps.mean(1) * weights).sum() / weights.sum()


def hard_ids(row: Row, label: Row, scores: dict[str, float], max_teacher: float) -> list[str]:
    """Wrong photos of one pack row that a review or the 32B judged, or that the 8B also calls wrong.

    The ranking loss pushes the closest wrong photos hardest, and a missed correct photo looks just like one. So a label that
    nobody checked, one that the train set has dropped since, and any query with a rejected target stay out.
    """
    if label.get("review_rejected_target_ids") or label.get("qwen32b_rejected_target_ids"):
        return []
    current, correct = set(label["hard_negative_ids"]), set(label["positive_ids"])
    judged = set(label.get("reviewed_negative_ids") or ()) | set(label.get("qwen32b_negative_ids") or ())
    return [i for i, _ in row["negatives"] if i not in correct
            and (i in judged or i in current and i in scores and scores[i] < max_teacher)]


def attach_hard(rows: list[Row], places: list[list[int]]) -> list[Row]:
    """Give each row its photos of the ranking loss, stored as positions in the negatives of the same row of the pack."""
    result = []
    for row, found in zip(rows, places, strict=True):
        if len(set(found)) != len(found) or any(not 0 <= n < len(row["negatives"]) for n in found):
            raise ValueError(f"Invalid photos for the ranking loss: {row['query_id']}")
        result.append(row | {"hard_ids": [row["negatives"][n][0] for n in found]})
    return result


@torch.no_grad()
def hard_report(samples: list[WeightedSample], gallery: torch.Tensor, margin: float, top: int) -> Row:
    """How often the original WeMM already breaks the margin. Measured on train queries, before the LoRA exists."""
    found: dict[str, list[tuple[float, float]]] = {}
    for s in samples:
        if s.hard is not None and len(s.hard):
            line = gallery @ s.original
            value = float(hard_ranking(line, s, margin, top))
            ahead = float(line[s.hard.to(line.device)].max() > line[s.labelled[s.signs > 0].to(line.device)].max())
            for name in (s.source, "all"):
                found.setdefault(name, []).append((value, ahead))
    return {name: dict(queries=len(v), active=round(float(np.mean([x > 0 for x, _ in v])), 4), mean=round(float(np.mean([x for x, _ in v])), 5),
                       wrong_first=round(float(np.mean([x for _, x in v])), 4)) for name, v in sorted(found.items())}


def drift(queries: torch.Tensor, samples: list[WeightedSample] | list[KeptQuery]) -> torch.Tensor:
    """1 - cosine between every new query vector and the one of the original WeMM. It needs no label and no teacher."""
    original = torch.stack([s.original for s in samples]).to(queries.device)
    return 1 - F.cosine_similarity(queries.float(), original.float(), dim=-1)


def check_kept(kept: list[Row], data: Row, cfg: Row) -> list[Row]:
    """The queries of the keep term: none is taught or held out, each has its own photo, and the pack holds every photo."""
    taught = data["epoch"] + data["probe"]
    photos = [i for r in kept for i in r["reference_ids"]]
    if (len(kept) != cfg["queries"] or len({r["query_id"] for r in kept}) != len(kept) or len(set(photos)) != len(photos)
            or any(set(r) != {"query_id", "source", "reference_ids", "text"} or r["source"] != cfg["source"]
                   or len(r["reference_ids"]) != 1 or not r["text"].strip() for r in kept)
            or {r["query_id"] for r in kept} & {r["query_id"] for r in taught}
            or set(photos) & {i for r in taught for i in r["reference_ids"]} or not set(photos) <= set(data["files"])):
        raise ValueError("Invalid queries for the keep term")
    Guard.assert_no_eval_overlap("WeMM V2-D keep term", set(photos))
    return kept


def prepare_data(data: Row, texts: dict[str, list], cfg: Row) -> tuple[list[Row], list[Row], Row]:
    """Take the sentence of every query from `texts`. V2-B restores released sentences there, V2-C does not."""
    if data["schedule"] != cfg["schedule"]:
        raise ValueError("The pack does not hold the pinned schedule")
    ids = set(data["files"])
    Guard.assert_no_eval_overlap("WeMM V2-B", ids | {i.split(":", 1)[-1] for i in ids})
    splits, coverage = {}, {}
    seen: set[str] = set()
    for split in ("epoch", "probe"):
        rows = []
        restored = missing_target = top_negative = 0
        for row in data[split]:
            key = row["query_id"]
            if key in seen:
                raise ValueError(f"Repeated V2-B query: {key}")
            seen.add(key)
            text, changed = texts.get(key, (row["text"], False))
            restored += int(changed)
            rows.append(row | {"text": text})
            listed = dict(row["listwise"])
            if not listed:
                raise ValueError(f"No teacher scores for {key}")
            missing_target += int(listed.keys().isdisjoint(dict(row["positives"])))
            top_negative += int(max(listed, key=listed.get) in dict(row["negatives"]))
        counts = dict(queries=len(rows), teacher_pairs=sum(len(r["listwise"]) for r in rows),
                      positives=sum(len(r["positives"]) for r in rows), negatives=sum(len(r["negatives"]) for r in rows),
                      restored=restored)
        if counts != cfg["expected"][split]:
            raise ValueError(f"Incomplete V2-B {split}: {counts}")
        coverage[split] = counts | dict(without_listed_positive=missing_target, top_is_negative=top_negative)
        splits[split] = rows
    return splits["epoch"], splits["probe"], coverage
