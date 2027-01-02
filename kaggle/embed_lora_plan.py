"""Labels, loss and selection rules of the query-side embedder LoRA. Nothing here needs a GPU."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

Row = dict[str, Any]
KS, WEIGHTS = (1, 5, 10, 25, 50), (0.30, 0.20, 0.20, 0.15, 0.15)
MARKER = re.compile(r"\[REF(\d)\]")
ORDINALS = ("first", "second", "third", "fourth")
STYLES = ("the {} image", "the {} photo", "image {}", "photo {}")


def stable(*parts: object) -> int:
    return int.from_bytes(sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def pick_queries(queries: list[Row], cfg: Row) -> list[int]:
    """Every query outside CIRR, then CIRR up to its share: hard targets first, never solved by text alone."""
    others = [n for n, q in enumerate(queries) if q["source"] != "CIRR"]
    cirr = [n for n, q in enumerate(queries) if q["source"] == "CIRR" and q["text_only_rank"] > cfg["solved_by_text"]]
    cirr.sort(key=lambda n: (queries[n]["base_rank"] <= cfg["outside_rank"], stable(queries[n]["query_id"])))
    quota = round(len(others) * cfg["cirr_share"] / (1 - cfg["cirr_share"]))
    return sorted(others + cirr[:quota])


def natural_text(text: str, key: str, epoch: int, marker_rate: float) -> str:
    """Name the reference photos in plain words, so the model does not depend on the [REF1] marker."""
    draw = stable(key, epoch)
    if not MARKER.search(text) or draw % 1000 < marker_rate * 1000:
        return text
    style = STYLES[draw // 1000 % len(STYLES)]

    def name(match: re.Match[str]) -> str:
        number = int(match[1])
        words = style.format(ORDINALS[number - 1] if style.startswith("the") else number)
        return words[0].upper() + words[1:] if match.start() == 0 else words

    return MARKER.sub(name, text)


@dataclass(slots=True)
class Sample:
    """One train query. All photos are positions in the gallery matrix."""

    query_id: str
    source: str
    paths: list[str]
    text: str
    weight: float
    positives: torch.Tensor
    hidden: torch.Tensor        # never a negative: references, matches, unclear or unscored close photos
    hard: torch.Tensor
    hard_log_weight: torch.Tensor
    listed: torch.Tensor
    teacher: torch.Tensor       # logits of the 8B teacher


def make_sample(q: Row, nearest: np.ndarray, place: dict[str, int], paths: dict[str, str], cfg: Row) -> Sample:
    positives = [place[i] for i in q["positive_ids"]]
    hard = {place[i]: w for i, w in zip(q["hard_negative_ids"], q["hard_negative_weights"], strict=True)}
    known = {place[i] for key in ("reference_ids", "ignore_ids", "target_copy_ids") for i in q[key] if i in place}
    hidden = (known | set(positives) | {int(n) for n in nearest if n >= 0}) - hard.keys()
    probs = torch.tensor(q["teacher_scores"], dtype=torch.float64).clamp(1e-6, 1 - 1e-6)
    teacher = torch.logit(probs)
    # The released target is a verified match, so no other photo of the list may outrank it.
    target = torch.tensor([i in set(q["positive_ids"]) for i in q["teacher_ids"]])
    if not positives or not target.any() or set(positives) & hard.keys():
        raise ValueError(f"Invalid labels: {q['query_id']}")
    teacher[target] = teacher.max()
    return Sample(q["query_id"], q["source"], [paths[i] for i in q["reference_ids"]], q["modification_text"],
                  cfg["outside_weight"] if q["base_rank"] > cfg["outside_rank"] else 1.0, torch.tensor(positives),
                  torch.tensor(sorted(hidden)), torch.tensor(list(hard), dtype=torch.long),
                  torch.tensor([math.log(w) for w in hard.values()], dtype=torch.float32),
                  torch.tensor([place[i] for i in q["teacher_ids"]]), teacher.float())


def info_nce(line: torch.Tensor, s: Sample, temperature: float, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Pull the correct photos above every gallery photo that is not hidden. Without `weights` they all count the same."""
    device = line.device
    shift = torch.zeros_like(line).index_put((s.hard.to(device),), s.hard_log_weight.to(device))
    shift = shift.index_fill(0, s.hidden.to(device), -torch.inf)
    negatives = torch.logsumexp(line / temperature + shift, dim=0)
    terms = F.softplus(negatives - line[s.positives.to(device)] / temperature)
    return terms.mean() if weights is None else (terms * weights.to(device)).sum()


def losses(cosine: torch.Tensor, samples: list[Sample], cfg: Row) -> torch.Tensor:
    """KL to the teacher list and InfoNCE against the whole gallery, one row per query, in FP32."""
    device, rows = cosine.device, []
    for line, s in zip(cosine.float(), samples, strict=True):
        student = F.log_softmax(line[s.listed.to(device)] / cfg["kl_temperature"], dim=0)
        teacher = F.log_softmax(s.teacher.to(device) / cfg["teacher_temperature"], dim=0)
        kl = F.kl_div(student, teacher, reduction="sum", log_target=True)
        rows.append(torch.stack((kl, info_nce(line, s, cfg["nce_temperature"]))))
    return torch.stack(rows)


def rate(step: int, total: int, warmup: float) -> float:
    ramp = max(1, round(total * warmup))
    return (step + 1) / ramp if step < ramp else (1 + math.cos(math.pi * (step - ramp) / max(1, total - ramp))) / 2


def points(ranking: list[str], positives: set[str]) -> tuple[float, float]:
    """Weighted AP@K and Recall@K of one query. Overall is the harmonic mean of their averages."""
    hits = np.cumsum([i in positives for i in ranking[:KS[-1]]] + [0] * (KS[-1] - len(ranking[:KS[-1]])))
    gain = np.cumsum(np.diff(hits, prepend=0) * hits / np.arange(1, KS[-1] + 1))
    return (sum(w * gain[k - 1] / min(k, len(positives)) for k, w in zip(KS, WEIGHTS, strict=True)),
            sum(w * hits[k - 1] / len(positives) for k, w in zip(KS, WEIGHTS, strict=True)))


def overall(values: np.ndarray) -> np.ndarray:
    """Overall score from an array whose last two axes are queries and (AP, recall)."""
    mean = values.mean(axis=-2)
    return 2 * mean[..., 0] * mean[..., 1] / np.maximum(mean.sum(axis=-1), 1e-12)


def paired_gain(new: np.ndarray, old: np.ndarray, draws: int, seed: int, groups: Sequence[Any] | None = None) -> Row:
    """Difference in Overall with a 95% interval from resampled queries, or from resampled groups of dependent queries."""
    rng = np.random.default_rng(seed)
    members: dict[Any, list[int]] = {}
    for n, group in enumerate(range(len(new)) if groups is None else groups):
        members.setdefault(group, []).append(n)
    rows = [np.array(v) for v in members.values()]
    picks = (np.concatenate([rows[i] for i in draw]) for draw in rng.integers(0, len(rows), (draws, len(rows))))
    gains = [float(overall(new[pick]) - overall(old[pick])) for pick in picks]
    low, high = np.percentile(gains, (2.5, 97.5))
    return {"gain": round(float(overall(new) - overall(old)), 6), "low": round(float(low), 6), "high": round(float(high), 6)}


def choose_finalists(base: Row, candidates: dict[str, Row], count: int) -> list[str]:
    """Best Recall@50 on all queries. A candidate must also raise it outside CIRR, which fills 58% of the set."""
    better = [name for name, r in candidates.items() if all(r[g]["Recall@50"] > base[g]["Recall@50"] for g in ("all", "non_CIRR"))]
    return sorted(better, key=lambda name: (-candidates[name]["all"]["Recall@50"], -candidates[name]["all"]["Overall_Score"], name))[:count]


def verdict(final: dict[str, Row], base: str = "base") -> Row:
    """Accept a LoRA only when Overall after the reranker rises on all queries and outside CIRR, at the same depth."""
    def score(name: str, group: str) -> float:
        return final[name][group]["Overall_Score"]

    accepted = [name for name in final if not name.startswith(f"{base}@")
                and all(score(name, g) > score(f"{base}@{name.rsplit('@', 1)[1]}", g) for g in ("all", "non_CIRR"))]
    pool = accepted + [name for name in final if name.startswith(f"{base}@")]
    return {"accepted": accepted, "best": max(pool, key=lambda name: score(name, "all")) if pool else None}
