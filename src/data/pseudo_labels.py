"""Conservative, grouped CIRR pseudo-label selection; no evaluation data input."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Any


def grouped_partitions(queries: list[Any], seed: int, calibration: float, audit: float) -> dict[str, str]:
    """Keep connected reference/group/target images in the same partition."""
    if not 0 <= calibration < 1 or not 0 <= audit < 1 or calibration + audit >= 1:
        raise ValueError("Invalid partition fractions")
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for query in queries:
        ids = sorted(set(query.reference_ids + query.group_members))
        for item in ids[1:]:
            a, b = find(ids[0]), find(item)
            parent[max(a, b)] = min(a, b)
    result = {}
    for query in queries:
        group = find(query.reference_ids[0])
        value = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:16], 16) / 2**64
        result[query.query_id] = "calibration" if value < calibration else (
            "audit" if value < calibration + audit else "train"
        )
    return result


def fit_thresholds(pairs: list[tuple[float, bool]], config: dict[str, Any]) -> dict[str, Any]:
    """Fit using annotated calibration pairs only, never unjudged candidates."""
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s, _ in pairs):
        raise ValueError("Teacher scores must be finite and in [0, 1]")
    if not 0 < config["target_precision"] <= 1 or config["min_accepted_per_class"] < 1:
        raise ValueError("Invalid calibration configuration")
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    result: dict[str, Any] = {"positive_threshold": None, "negative_threshold": None,
                              "positives": positives, "negatives": negatives,
                              "scope": "annotated CIRR groups only; not precision on unjudged images"}
    if positives < config["min_calibration_positives"] or negatives < config["min_calibration_negatives"]:
        result["status"] = "insufficient_calibration; unjudged candidates remain unknown"
        return result
    for positive, key in ((True, "positive_threshold"), (False, "negative_threshold")):
        buckets: dict[float, list[bool]] = defaultdict(list)
        for score, label in pairs:
            buckets[score].append(label)
        correct = total = 0
        for score in sorted(buckets, reverse=positive):
            labels = buckets[score]
            correct += sum(label == positive for label in labels)
            total += len(labels)
            if total >= config["min_accepted_per_class"] and correct / total >= config["target_precision"]:
                result[key] = score
    high, low = result["positive_threshold"], result["negative_threshold"]
    if high is not None and low is not None and low >= high:
        result["positive_threshold"] = result["negative_threshold"] = None
    result["status"] = "fitted" if any(result[k] is not None for k in (
        "positive_threshold", "negative_threshold")) else "no_reliable_threshold"
    return result


def select_label(known: str, score: float, thresholds: dict[str, Any], weight: float) -> dict[str, Any]:
    """Preserve original positives/negatives and explicitly ambiguous annotations."""
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid teacher score")
    if known in ("positive", "negative"):
        return {"label": known, "label_source": "cirr_annotation", "weight": 1.0}
    if known not in ("ambiguous", "unjudged") or not 0 < weight <= 1:
        raise ValueError("Invalid label or pseudo-label weight")
    high, low = thresholds.get("positive_threshold"), thresholds.get("negative_threshold")
    label = "unknown"
    if known == "unjudged":
        if high is not None and score >= high:
            label = "positive"
        elif low is not None and score <= low:
            label = "negative"
    return {"label": label, "label_source": "teacher_pseudo" if label != "unknown" else known,
            "weight": weight if label != "unknown" else 0.0}
