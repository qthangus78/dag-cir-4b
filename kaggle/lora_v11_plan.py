"""Training lists of V11 and V11-B: 32 photos per query from the S1 and 8B scores, and plain names for the reference photos.

The finished V11 run used commit 2c6b361. V11-B repairs its data: every reviewed label is used, correct photos get the top
score of their list, and a review overrules the 8B. See ADR 0028.
"""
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
PACK_OF = {"v11b": "v11b", "v11c": "v11c", "v12": "v11b", "v12d": "v11c"}   # the train pack of each version


def settings(version: str = "v11b") -> Row:
    """The V11 recipe with the query counts of one pack. V12 and V12-D change the training on top."""
    if version not in PACK_OF:
        raise ValueError(f"Unknown version {version}")

    def load(name: str) -> Row:
        return yaml.safe_load((CONFIGS / f"reranker_lora_{name}.yaml").read_bytes())

    cfg = load("v11")
    counts = cfg.pop("v11b_expected")
    pack = PACK_OF[version]
    cfg["queries"] |= {"expected": counts} if pack == "v11b" else load(pack)["queries"]
    for name in {"v12": ("v12",), "v12d": ("v12", "v12d")}.get(version, ()):
        cfg |= load(name)
    return cfg


def balance(row: Row) -> Row:
    """Give the correct photos the total weight of the wrong ones, so the label loss cannot move every p_yes of a query up.

    KL ignores the level of the scores, so nothing else would hold it. Without a wrong photo the label loss is off, and a
    correct photo outside the 8B list has nothing left to teach.
    """
    mass = sum(w for _, w in row["negatives"])
    listed = {i for i, _ in row["listwise"]}
    return row | {"positives": [(i, w * mass) for i, w in row["positives"] if mass or i in listed]}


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


def positive_weights(source: str, gt: list[str], extra: list[str], reviewed: Collection[str], cfg: Row) -> list[tuple[str, float]]:
    """The V10 split of the positive weight between released targets and added labels. Unreviewed LaSCo labels get less."""
    mass = cfg["rho"] * len(extra) / (len(extra) + cfg["kappa"])
    if source == "LaSCo" and not set(extra) <= set(reviewed):
        mass = cfg["provisional_mass"]
    return [(i, (1 - mass) / len(gt)) for i in gt] + [(i, mass / len(extra)) for i in extra]


def make_row(query: Row, label: Row, order: list[str], scores: dict[str, float], banned: Collection[str],
             same: dict[str, str], cfg: Row) -> Row:
    """One training row. `banned` holds validation photos, `same` maps a photo to the ID of its identical picture.

    Every correct photo in the list gets the top logit, also a released target that the 8B never scored. Two sources
    disagree about a released target that the review rejected, so it keeps its own score, and that review cannot overrule
    the 8B. The same holds for the verdicts of the 32B on a query whose released target it rejected. Any other negative of a
    review or of the 32B stays a negative, and leaves the list where the 8B prefers it to the correct photos.
    """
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

    def content(ids: Collection[str]) -> set[str]:
        return {same.get(i, i) for i in ids}

    logits = {i: round(teacher_logit(scores[i]), 9) + 0.0 for i in scores}
    seen = set(taken)
    positives = fresh(gt, seen)
    extra = fresh([i for i in label["positive_ids"] if i not in gt], seen)
    weights = positive_weights(source, positives, extra, label.get("reviewed_positive_ids", ()), cfg)
    ceiling = max((logits[i] for i, _ in weights if i in logits), default=0.0)
    limit = teacher_logit(cfg["lists"]["max_negative"])

    def contested(i: str) -> bool:
        return i in logits and (logits[i] > ceiling or logits[i] >= limit)

    rejected = set(label.get("review_rejected_target_ids", ()))
    reviewed = set() if rejected else set(label.get("reviewed_negative_ids", ()))
    if not rejected and not label.get("qwen32b_rejected_target_ids"):
        reviewed |= set(label.get("qwen32b_negative_ids") or ())
    negatives = [i for i in fresh(label["hard_negative_ids"], seen) if i in reviewed or not contested(i)]
    overruled = content([i for i in negatives if contested(i)])
    lifted = content([i for i, _ in weights if i not in rejected])

    # Targets first, so an identical copy never replaces the released photo.
    known = {i: 1.0 for i in positives if i not in rejected} | scores
    allowed = {i for i in fresh([i for i in gt if i in known] + order, set(taken)) if same.get(i, i) not in overruled}
    group = choose([i for i in order if i in allowed], {i: known[i] for i in allowed}, gt, cfg["lists"], query["query_id"])
    top = max((logits[i] for i in group if i in logits), default=0.0)
    wrong = content(negatives)
    group = [i for i in group if same.get(i, i) not in wrong or logits[i] < top]   # no wrong photo beside the lifted ones
    if len(group) < 8:
        raise ValueError(f"Short list: {query['query_id']}")
    listwise = sorted(((i, top if same.get(i, i) in lifted else logits[i]) for i in group), key=lambda pair: (-pair[1], pair[0]))
    share = cfg["negative_weight"][source] / max(1, len(negatives))
    return dict(query_id=query["query_id"], source=source, text=train_text(query["modification_text"], query["query_id"]),
                reference_ids=refs, listwise=listwise, positives=weights,
                negatives=[(i, share) for i in negatives], dropped=len(label["hard_negative_ids"]) - len(negatives), overruled=len(overruled))


def pick(rows: dict[str, Row], seen: Collection[str], full: Collection[str], cfg: Row,
         judged: Collection[str] = ()) -> tuple[list[Row], list[Row]]:
    """Hold out the KL probe from queries that V10 never saw, then draw one shuffled epoch. `full` has 8B scores of the S1 top 50.

    CIRR queries in `judged` are taken before all others.
    """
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
        epoch += sorted(ids, key=lambda i: (i not in judged, i in seen, i not in full))[:rules["cirr"]] if source == "CIRR" else ids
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
                probe_images=sum(len(r["listwise"]) for r in probe), dropped_negatives=sum(r["dropped"] for r in epoch),
                overruled_scores=sum(r["overruled"] for r in epoch),
                positives=sum(len(r["positives"]) for r in epoch), negatives=sum(len(r["negatives"]) for r in epoch),
                without_negative=dict(Counter(r["source"] for r in epoch if not r["negatives"])),
                without_listed_target=sum(not {i for i, _ in r["listwise"]} & {i for i, _ in r["positives"]} for r in epoch))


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
