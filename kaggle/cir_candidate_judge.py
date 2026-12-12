"""Validate visual evidence and resolve checklist logic for the Source-ID judge."""
from __future__ import annotations

from dataclasses import dataclass
from json import loads
import re


STATUSES = {"pass", "fail", "uncertain"}


OBSTRUCTIONS = {"none", "small", "occluded", "indistinct", "other"}


NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|single|pair|couple|several|multiple)"


CUES = {
    "quantity": re.compile(rf"\b(?:{NUMBER}|both|each|all|at least|at most|only one)\b", re.I),
    "orientation": re.compile(r"\b(?:clockwise|counterclockwise|upside[- ]down|(?:face[sd]?|facing|"
                              r"point(?:s|ed|ing)?|turn(?:s|ed|ing)?|look(?:s|ed|ing)?)\s+"
                              r"(?:(?:to|toward)\s+(?:the\s+)?)?(?:left|right|ahead|forward|away|back(?:ward)?|"
                              r"at the camera|towards?(?: the camera)?)|facing\s+\w+|from behind|"
                              r"side view|rear view|front view)\b", re.I),
    "negation": re.compile(r"\b(?:no|not|without|neither|nor|remove|removes|removed|exclude|excluding|"
                           r"missing|absent)\b", re.I),
    "comparison": re.compile(r"\b(?:(?:more|less|fewer|closer|farther|further|bigger|smaller|larger|"
                             r"shorter|taller|longer|brighter|darker|older|younger)(?!\s+(?:than\s+)?\d)"
                             r"|(?:\w+er)\s+than|compared (?:to|with)|(?:the )?same (?:number|size|color|"
                             r"colour|angle|distance|amount|orientation|type))\b", re.I),
    "relation": re.compile(r"\b(?:behind|in front of|next to|above|below|under|between|"
                           r"on top of|(?:left|right) of|(?:on|at) (?:the )?(?:left|right)|"
                           r"(?:left|right)(?:-hand)? side|leftmost|rightmost)\b", re.I),
    "alternative": re.compile(r"\b(?:or|either|alternatively)\b", re.I),
}


@dataclass(frozen=True, slots=True)
class Cue:
    kind: str
    start: int
    end: int
    span: str


def cues(text: str) -> list[Cue]:
    return sorted((Cue(kind, match.start(), match.end(), match.group())
                   for kind, pattern in CUES.items() for match in pattern.finditer(text)),
                  key=lambda row: (row.start, row.kind))


def context_span(text: str, cue: Cue) -> str:
    """Keep the cue in a short source clause, including objects or alternatives nearby."""
    if cue.kind == "alternative":
        return text
    start = max(text.rfind(",", 0, cue.start), text.rfind(";", 0, cue.start)) + 1
    tail = re.search(r"[,;.!?]", text[cue.end:])
    end = cue.end + tail.start() if tail else len(text)
    return text[start:end].strip()


def decode(text: str) -> dict:
    def unique(pairs: list[tuple]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    text = text.strip()
    fence = re.fullmatch(r"[\x60]{3}(?:json)?\s*(.*?)\s*[\x60]{3}", text, re.I | re.S)
    if fence:
        text = fence[1]
    result = loads(text, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def check_evidence(row: dict, relative: bool = False) -> dict:
    if not isinstance(row, dict):
        raise ValueError("Expected a condition object")
    candidate = row.get("candidate_evidence", row["evidence"])
    reference = row.get("reference_evidence", "")
    if (row["status"] not in STATUSES or type(row["localized"]) is not bool
            or any(not isinstance(value, str) for value in (row["evidence"], candidate, reference))):
        raise ValueError("Invalid condition status or evidence")
    candidate, reference = candidate.strip(), reference.strip()
    missing = not candidate or (relative and not reference)
    result = {key: value for key, value in row.items() if key not in {"reference_evidence", "candidate_evidence"}}
    result.update(evidence=candidate, status="uncertain" if missing else row["status"],
                  insufficient_evidence=missing)
    if reference:
        result["reference_evidence"] = reference
    return result


def logic_ids(tree: object, depth: int = 0) -> list[str]:
    if isinstance(tree, str):
        return [tree]
    if (depth >= 12 or not isinstance(tree, dict) or len(tree) != 1):
        raise ValueError("Invalid check logic")
    op, children = next(iter(tree.items()))
    if op not in ("all", "any") or not isinstance(children, list) or len(children) < 2:
        raise ValueError("Expected a nontrivial all/any expression")
    return [item for child in children for item in logic_ids(child, depth + 1)]


def has_any(tree: object) -> bool:
    return isinstance(tree, dict) and ("any" in tree or any(has_any(child) for child in tree["all"]))


def evaluate(tree: object, values: dict[str, str]) -> str:
    if isinstance(tree, str):
        return values[tree]
    op, children = next(iter(tree.items()))
    states = [evaluate(child, values) for child in children]
    decisive, opposite = ("fail", "pass") if op == "all" else ("pass", "fail")
    if decisive in states:
        return decisive
    return opposite if all(state == opposite for state in states) else "uncertain"


def covers(span: str, text: str, cue: Cue) -> bool:
    return any(match.start() <= cue.start and match.end() >= cue.end
               for match in re.finditer(re.escape(span), text))


def needs_reference(span: str) -> bool:
    if not CUES["comparison"].search(span):
        return False
    # A stated comparator can be another object or a threshold within the candidate.
    comparator = re.search(r"\b(?:than|compared (?:to|with)|same \w+ as)\s+(\w.*)", span, re.I)
    return comparator is None or bool(re.search(
        r"\b(?:reference|original|source|first (?:image|photo)|before|pictured)\b", comparator[1], re.I
    ))


def parse_main(raw: str, modification: str) -> dict:
    obj = decode(raw)
    near_match = obj.get("near_match", False)
    similarity = obj.get("similarity_evidence", "")
    if (obj["edit"] not in STATUSES or obj["preserve"] not in STATUSES or type(near_match) is not bool
            or not isinstance(similarity, str) or (near_match and not similarity.strip())
            or not isinstance(obj["checks"], list)
            or not 1 <= len(obj["checks"]) <= 32):
        raise ValueError("Invalid main response")
    checks = []
    flags = cues(modification)
    for row in obj["checks"]:
        if not isinstance(row, dict):
            raise ValueError("Expected a condition object")
        span = row["source_span"]
        compared = row.get("comparison_subjects", [])
        obstruction = row.get("obstruction", "none")
        if (not isinstance(span, str) or not span.strip() or span not in modification
                or not isinstance(row["id"], str) or not re.fullmatch(r"c[1-9]\d*", row["id"])
                or row["kind"] not in {"edit", "preserve"} or obstruction not in OBSTRUCTIONS
                or not isinstance(row["subject"], str) or not isinstance(compared, list)
                or len(compared) > 2 or any(not isinstance(subject, str) for subject in compared)):
            raise ValueError("Invalid check or non-verbatim source_span")
        relative = any(cue.kind == "comparison" and covers(span, modification, cue)
                       and needs_reference(context_span(modification, cue)) for cue in flags)
        condition = check_evidence({**row, "obstruction": obstruction}, relative)
        condition["relative"] = relative or bool(condition.get("reference_evidence"))
        checks.append(condition)
    check_ids = [check["id"] for check in checks]
    logic = obj.get("logic", check_ids[0] if len(check_ids) == 1 else {"all": check_ids})
    if sorted(logic_ids(logic)) != sorted(set(check_ids)) or len(check_ids) != len(set(check_ids)):
        raise ValueError("Every distinct check must appear exactly once in logic")
    if has_any(logic) and not any(cue.kind == "alternative" for cue in flags):
        raise ValueError("The source does not contain an explicit alternative")
    return {**obj, "near_match": near_match, "similarity_evidence": similarity, "logic": logic, "checks": checks}


def uncaptured_alternative(main: dict, modification: str, cue: Cue) -> bool:
    # A single observed detail may explicitly evaluate all allowed values for the same subject.
    direct = [row for row in main["checks"] if covers(row["source_span"], modification, cue)]
    return not has_any(main["logic"]) and (len(direct) != 1 or len(cues(direct[0]["source_span"])) > 3)


def judge_label(main: dict | None, checks: list[dict], logic: object, manual: bool = False) -> str:
    if main is None or manual:
        return "uncertain"
    values = {row["id"]: row["status"] for row in checks}
    status = evaluate(logic, values)
    if status == "pass":
        return "positive"
    if status != "fail":
        return "uncertain"
    decisive = [row for row in checks if row["status"] == "fail"
                and evaluate(logic, {**values, row["id"]: "pass"}) == "pass"]
    if (len(decisive) == 1 and decisive[0]["localized"] and main["near_match"]
            and main["similarity_evidence"].strip()):
        return "hard_negative"
    return "negative"


def original_label(main: dict | None, modification: str) -> str:
    if main is None:
        return "uncertain"
    alternative_missing = any(cue.kind == "alternative" and uncaptured_alternative(main, modification, cue)
                              for cue in cues(modification))
    return judge_label(main, main["checks"], main["logic"], alternative_missing)
