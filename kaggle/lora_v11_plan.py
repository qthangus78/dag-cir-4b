"""V11 training lists: 32 photos per query from the S1 and 8B scores, and plain names for the reference photos."""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from hashlib import sha256
import json
import math
import random
from typing import Any

import yaml

from embed_lora_plan import natural_text
from lora_data import CONFIGS, Row
from lora_v10_plan import images, teacher_logit

OA = "OACIRR Fashion"


def settings() -> Row:
    return yaml.safe_load((CONFIGS / "reranker_lora_v11.yaml").read_bytes())


def train_text(text: str, query_id: str) -> str:
    """No [REF1] marker is left. Each MERIT query gets one of four plain ways to name its photos."""
    return natural_text(text, query_id, 0, 0.0)


def targets_of(label: Row) -> list[str]:
    """Correct photos of the release, before any added label.

    The embedder labels leave out released targets that the 8B scores below 0.08 when another target remains (ADR 0025).
    """
    if "ignore_ids" in label:
        return [i for i in label["target_hard"] if i in set(label["positive_ids"])]
    if label["source"] in (OA, "LaSCo"):
        return label.get("original_positive_ids") or label["positive_ids"]
    return label.get("target_hard") or label.get("released_target_ids") or label["positive_ids"]


def choose(order: list[str], scores: dict[str, float], targets: Collection[str], cfg: Row, seed: str) -> list[str]:
    """Photos of one training list. `order` is the S1 ranking and may miss a target that the 8B has scored."""
    size = cfg["teacher"] + cfg["stage1"] + cfg["random"]
    wanted = [i for i in dict.fromkeys(targets) if i in scores][:size // 2]
    ranked = sorted(order, key=lambda i: (-scores[i], order.index(i)))
    chosen = list(dict.fromkeys(wanted + ranked[:cfg["teacher"]]))
    chosen += [i for i in order if i not in chosen][:cfg["stage1"]]
    rest = [i for i in order if i not in chosen]
    room = max(0, size - len(chosen))
    chosen += rest if len(rest) <= room else random.Random(seed).sample(rest, room)
    return sorted(chosen[:size], key=lambda i: (-scores[i], i))


def positive_weights(source: str, gt: list[str], extra: list[str], cfg: Row) -> list[tuple[str, float]]:
    """The V10 split of the positive weight between released targets and added labels."""
    mass = cfg["rho"] * len(extra) / (len(extra) + cfg["kappa"])
    if source == "LaSCo" and extra:
        mass = cfg["provisional_mass"]
    return [(i, (1 - mass) / len(gt)) for i in gt] + [(i, mass / len(extra)) for i in extra]


def make_row(query: Row, label: Row, order: list[str], scores: dict[str, float], banned: Collection[str],
             same: dict[str, str], cfg: Row) -> Row:
    """One training row. `banned` holds validation photos, `same` maps a photo to the ID of its identical picture."""
    source, refs = query["source"], query["reference_ids"]
    taken = {same.get(i, i) for i in refs}
    gt = [i for i in dict.fromkeys(targets_of(label)) if i not in banned and same.get(i, i) not in taken]
    if not gt:
        raise ValueError(f"No usable target: {query['query_id']}")

    def fresh(ids: list[str], seen: set[str]) -> list[str]:
        kept = []
        for i in ids:
            key = same.get(i, i)
            if i not in banned and key not in seen:
                seen.add(key)
                kept.append(i)
        return kept

    # Targets first, so an identical copy never replaces the released photo.
    allowed = set(fresh([i for i in gt if i in scores] + order, set(taken)))
    group = choose([i for i in order if i in allowed], {i: scores[i] for i in allowed}, gt, cfg["lists"], query["query_id"])
    if len(group) < 8:
        raise ValueError(f"Short list: {query['query_id']}")
    logits = {i: round(teacher_logit(scores[i]), 9) + 0.0 for i in scores}
    seen = set(taken)
    positives = fresh(gt, seen)
    extra = fresh([i for i in label["positive_ids"] if i not in gt], seen)
    weights = positive_weights(source, positives, extra, cfg)
    ceiling = max((logits[i] for i, _ in weights if i in logits), default=0.0)
    limit = teacher_logit(cfg["lists"]["max_negative"])
    negatives = [i for i in fresh(label["hard_negative_ids"], seen)
                 if i not in logits or (logits[i] <= ceiling and logits[i] < limit)]
    share = cfg["negative_weight"][source] / max(1, len(negatives))
    return dict(query_id=query["query_id"], source=source, text=train_text(query["modification_text"], query["query_id"]),
                reference_ids=refs, listwise=[(i, logits[i]) for i in group], positives=weights,
                negatives=[(i, share) for i in negatives], dropped=len(label["hard_negative_ids"]) - len(negatives))


def pick(rows: dict[str, Row], seen: Collection[str], full: Collection[str], cfg: Row) -> tuple[list[Row], list[Row]]:
    """Hold out the KL probe from queries that V10 never saw, then draw one shuffled epoch."""
    rng, rules = random.Random(cfg["seed"]), cfg["queries"]
    by_source: dict[str, list[str]] = {}
    for i in sorted(rows):
        by_source.setdefault(rows[i]["source"], []).append(i)
    for ids in by_source.values():
        rng.shuffle(ids)
    probe = [i for source, count in rules["probe"].items()
             for i in [j for j in by_source[source] if j not in seen and j in full][:count]]

    def photos(i: str) -> set[str]:
        return {*rows[i]["reference_ids"], *(j for j, _ in rows[i]["positives"])}

    held, epoch = set(probe), []
    shown = set().union(*map(photos, probe))
    for source, ids in by_source.items():
        ids = [i for i in ids if i not in held and not photos(i) & shown]
        epoch += sorted(ids, key=lambda i: i in seen)[:rules["cirr"]] if source == "CIRR" else ids
    rng.shuffle(epoch)
    return [rows[i] for i in epoch], [rows[i] for i in probe]


def digest(epoch: list[Row], probe: list[Row]) -> str:
    return sha256(json.dumps([epoch, probe], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def check(epoch: list[Row], probe: list[Row], banned: Collection[str], cfg: Row) -> Row:
    """Refuse a schedule that leaks validation photos or breaks a list. Returns the counts for the log."""
    ids = [r["query_id"] for r in epoch + probe]
    size = sum(cfg["lists"][k] for k in ("teacher", "stage1", "random"))
    for r in epoch + probe:
        used = images(r)
        if (set(used) | set(r["reference_ids"])) & set(banned):
            raise ValueError(f"Validation photo in {r['query_id']}")
        if (set(used) & set(r["reference_ids"]) or not 8 <= len(r["listwise"]) <= size or "[REF" in r["text"]
                or len({i for i, _ in r["listwise"]}) != len(r["listwise"])
                or not math.isclose(sum(w for _, w in r["positives"]), 1.0)):
            raise ValueError(f"Invalid training row {r['query_id']}")
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated query")
    counts = Counter(r["source"] for r in epoch)
    if counts != Counter(cfg["queries"]["expected"]):
        raise ValueError(f"Unexpected source counts {dict(counts)}")
    return dict(queries=len(epoch), images=sum(len(images(r)) for r in epoch), by_source=dict(counts), probe=len(probe),
                probe_images=sum(len(r["listwise"]) for r in probe), dropped_negatives=sum(r["dropped"] for r in epoch))


def join_scores(history: dict[str, float], scores: dict[str, float], query_id: str) -> dict[str, float]:
    """Older 8B scores of the same query join the new list. Released targets often lie outside the S1 top 50."""
    if any(i in scores and scores[i] != p for i, p in history.items()):
        raise ValueError(f"Conflicting 8B scores: {query_id}")
    return history | scores


def shorter(total: int, step: int, seconds_per_step: float, seconds_left: float) -> int:
    """Steps that still fit, possibly none. The epoch is shuffled, so a cut keeps the source mix."""
    return min(total, step + max(0, int(seconds_left / seconds_per_step)))


def outcome(step: int, planned: int, initial: float, final: float, min_drop: float) -> str:
    """Only full_epoch and time_truncated adapters go on to validation."""
    if final > (1 - min_drop) * initial:
        return "kl_failed"
    return "full_epoch" if step == planned else "time_truncated"
