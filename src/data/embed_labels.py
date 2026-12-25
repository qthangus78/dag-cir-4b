"""Choose the training images of one query from released labels and offline 8B teacher scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(slots=True, frozen=True)
class ImageRules:
    max_per_query: int
    released_max_score: float
    mined_max_score: float
    mined_weight: float
    extra_min_score: float
    unscored_weight: float
    min_target_score: float = 0.0
    disputed_weight: float = 1.0

    @classmethod
    def from_config(cls, config: Mapping) -> ImageRules:
        negatives = config["negatives"]
        return cls(negatives["max_per_query"], negatives["released_max_score"], negatives["mined_max_score"],
                   negatives["mined_weight"], config["positives"]["extra_min_score"], negatives["unscored_weight"],
                   config["positives"]["min_target_score"], negatives["disputed_weight"])


@dataclass(slots=True)
class ImageChoice:
    positive_ids: list[str]
    hard_negative_ids: list[str]
    hard_negative_weights: list[float]
    ignore_ids: list[str]
    dropped_negative_ids: list[str]
    target_score: float | None


def choose_images(targets: Sequence[str], references: Sequence[str], released_negatives: Sequence[str],
                  scores: Mapping[str, float], rules: ImageRules, extra_positives: Sequence[str] = (),
                  doubtful: Sequence[str] = ()) -> ImageChoice:
    """Pick positives and the hardest safe negatives.

    Released targets stay positive. When a query has several, those that score below ``min_target_score`` only
    go to ``ignore_ids``, as long as another target is trusted.
    Released negatives stay unless the teacher calls them a match. One that scores at least as high as the target
    gets a lower weight, because the label and the teacher disagree.
    A query without released negatives uses teacher candidates that score clearly low, at a lower weight.
    ``extra_positives`` stay positive only when the teacher agrees. An image that anyone once called a match
    (also ``doubtful``) never becomes a negative. Such images, and unlabelled ones that the teacher finds
    plausible, go to ``ignore_ids``, so a trainer can keep them out of the random gallery negatives.
    """
    blocked = {*targets, *references}
    known = [scores[i] for i in targets if i in scores]
    target_score = max(known) if known else None
    positives = [*dict.fromkeys(targets)]
    trusted = [i for i in positives if scores.get(i, 1.0) >= rules.min_target_score]
    weak = {*positives} - {*trusted} if trusted else set()
    positives = trusted or positives
    positives += [i for i in dict.fromkeys(extra_positives)
                  if i not in blocked and scores.get(i, 0.0) >= rules.extra_min_score]
    blocked |= set(positives)
    unsure = {*extra_positives, *doubtful} - blocked
    blocked |= unsure
    dropped: list[str] = []
    if released_negatives:
        candidates = [i for i in dict.fromkeys(released_negatives) if i not in blocked]
        dropped = [i for i in candidates if scores.get(i, 0.0) >= rules.released_max_score]
        pool = [i for i in candidates if i not in dropped]
        weights = {i: 1.0 if i in scores else rules.unscored_weight for i in pool}
        if target_score is not None:
            weights |= {i: rules.disputed_weight for i in pool if scores.get(i, -1.0) >= target_score}
    else:
        pool = [i for i, score in scores.items() if i not in blocked and score < rules.mined_max_score]
        weights = dict.fromkeys(pool, rules.mined_weight)
    # Highest teacher score first: the most confusing images that are still safe negatives.
    negatives = sorted(pool, key=lambda i: (-scores.get(i, -1.0), i))[:rules.max_per_query]
    used = blocked | set(pool)
    ignore = sorted(unsure | weak | {i for i, score in scores.items() if i not in used and score >= rules.mined_max_score})
    return ImageChoice(positives, negatives, [weights[i] for i in negatives], ignore, dropped, target_score)


def keep_best(rows: Sequence[tuple[str, str, float]], quota: Mapping[str, int]) -> set[str]:
    """Keep the queries whose target the teacher trusts most, inside each category.

    ``rows`` holds (query ID, category, target score). ``quota`` holds the number to keep per category.
    """
    kept: set[str] = set()
    for category, count in quota.items():
        ranked = sorted((r for r in rows if r[1] == category), key=lambda r: (-r[2], r[0]))
        kept.update(r[0] for r in ranked[:count])
    return kept
