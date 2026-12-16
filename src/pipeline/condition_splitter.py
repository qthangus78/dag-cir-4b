"""Conservative deterministic condition extraction for the shared Qwen pipeline."""

from __future__ import annotations

import re
from typing import Callable

from src.data.handoff import Condition, ConditionSet, ambiguous

_ROLE = re.compile(r"\b(?:(first|second|third|fourth|fifth) (?:image|photo)|(?:image|photo) #?([1-9]\d*))\b", re.I)
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_CLAUSE = re.compile(r"\s*(?:;|\band\b)\s*", re.I)
_UNSAFE_SCOPE = re.compile(r"\b(?:either|or|unless|except|not only|neither|nor)\b", re.I)
_ABSENCE = re.compile(r"^without\s+(.+)$", re.I)
SPLITTER_ID = "explicit-image-roles-v1"


def split_conditions(query_id: str, text: str, reference_ids: list[str]) -> ConditionSet:
    """Check explicit role clauses; ambiguous scope goes through the holistic verifier."""
    if len(reference_ids) < 2 or _UNSAFE_SCOPE.search(text):
        return ambiguous(query_id, "no_separable_reference_roles", SPLITTER_ID)

    conditions = []
    roles = set()
    for number, clause in enumerate(_CLAUSE.split(text.strip(" .?!")), 1):
        matches = list(_ROLE.finditer(clause))
        absent = _ABSENCE.fullmatch(clause)
        if absent and not matches:
            conditions.append(Condition(str(number), None, f"The image contains {absent[1]}.", True, True))
            continue
        if len(matches) != 1:
            return ambiguous(query_id, "ambiguous_clause_reference", SPLITTER_ID)
        role = matches[0]
        position = int(role[2]) if role[2] else _ORDINALS[role[1].lower()]
        if position > len(reference_ids) or not (clause[:role.start()] + clause[role.end():]).strip(" ,."):
            return ambiguous(query_id, "invalid_clause_reference", SPLITTER_ID)
        reference = reference_ids[position - 1]
        roles.add(reference)
        conditions.append(Condition(str(number), reference, _ROLE.sub("the reference image", clause), True, False))
    if len(roles) < 2:
        return ambiguous(query_id, "fewer_than_two_reference_roles", SPLITTER_ID)

    result = ConditionSet(query_id, "ok", "auto", SPLITTER_ID, conditions)
    result.validate(reference_ids)
    return result


# ------------------------------------------------------------ clause splitter --
# Rules written from CIRR train captions only (no PinPoint text, DR-02). They split
# a modification text into at most four clauses and classify each one:
#   removal ("remove the leash", "no people") -> global presence check, negated;
#   relative ("make it red", "add one more dog") -> checked against the reference;
#   descriptive ("two dogs in the snow")        -> global check of the candidate alone.
# Anything the rules cannot read safely stays ambiguous and is scored holistically.
CLAUSE_SPLITTER_ID = "clause-split-v1"
SPLITTERS = ("explicit_roles", "clauses")
MAX_CLAUSES = 4
_ACTION = (
    r"add|remove|make|change|replace|put|place|turn|flip|rotate|move|show|have|keep|take|get|let|use|"
    r"swap|switch|zoom|crop|focus|set|give|include|delete|erase|bring|position|leave|increase|decrease|"
    r"reduce|enlarge|shift|convert|transform|paint|colou?r|fill|hide|darken|lighten|brighten|eliminate"
)
_STARTS_CLAUSE = re.compile(
    rf"^(?:(?:{_ACTION})\b|(?:no|without)\s+\w"
    r"|(?:it|they|he|she|there|this|that|its|their|the\s+\w+(?:\s+\w+)?)\s+"
    r"(?:is|are|was|were|has|have|should|must|now|looks?|sits?|stands?|lies?|lays?|faces?|facing)\b)",
    re.I,
)
_HARD_BREAK = re.compile(r"\s*(?:;|(?<=[a-z])\.\s+|,?\s+(?:but|while|whereas|and then|then)\s+)\s*", re.I)
_SOFT_BREAK = re.compile(r"(\s*,\s*and\s+|\s*,\s*|\s+and\s+)", re.I)
_LEADING_FILLER = re.compile(r"^(?:and|also|please|then|just)\s+", re.I)
_FRAMING = re.compile(
    r"^(?:(?:the\s+)?(?:target(?:ed)?\s+)?(?:image|photo|picture|pic)\s+(?:should\s+)?"
    r"(?:shows?|contains?|features?|depicts?|has|had|have)\s+"
    r"|(?:the\s+)?target(?:ed)?\s+(?:should\s+)?(?:shows?|contains?|has|had|have)\s+|(?:shows?|showing)\s+)",
    re.I,
)
_REMOVAL = re.compile(
    r"^(?:remove|delete|erase|eliminate|get rid of|take away|take out|without|no|there (?:is|are) no)\s+"
    r"(?:all\s+(?:of\s+)?)?(.+)$",
    re.I,
)
_NOT_A_REMOVAL = re.compile(r"^(?:longer|more|less|other|one|two|three|some|half|a few|several|part|\d+)\b", re.I)
_INNER_NEGATION = re.compile(r"\b(?:not|never|nothing|none)\b|n't\b", re.I)
_RELATIVE = re.compile(
    r"\b(?:same|similar|different|another|other|instead|rather|more|less|fewer|extra|additional|"
    r"closer|further|farther|bigger|larger|smaller|wider|narrower|taller|shorter|higher|lower|darker|"
    r"lighter|brighter|change|changed|make|made|turn|replace|add|added|keep|still|now|also|again|zoom|"
    r"zoomed|flip|flipped|rotate|rotated|reference|original|current|this|it|its|them|they|their|"
    r"swap|switch|move|remove|only|double|triple|half|darken|lighten|brighten|enlarge|increase|decrease|"
    r"reduce|shift|convert|transform|missing|gone|removed|replaced)\b|\b\w+er than\b",
    re.I,
)


def _clauses(text: str) -> list[str]:
    """Split on hard breaks always; on commas / 'and' only when a new clause starts."""
    out: list[str] = []
    for part in _HARD_BREAK.split(text):
        pieces = _SOFT_BREAK.split(part)  # [clause, separator, clause, separator, ...]
        current = pieces[0]
        for separator, piece in zip(pieces[1::2], pieces[2::2]):
            if _STARTS_CLAUSE.match(piece):
                out.append(current)
                current = piece
            else:
                current = f"{current}{separator}{piece}"
        out.append(current)
    cleaned = []
    for clause in out:
        clause = _LEADING_FILLER.sub("", clause.strip(" ,.;:!?")).strip(" ,.;:!?")
        if re.search(r"[A-Za-z]", clause):
            cleaned.append(clause)
    return cleaned


def _sentence(text: str) -> str:
    text = text.strip(" ,.;:!?")
    return text[0].upper() + text[1:] + "."


def split_clauses(query_id: str, text: str, reference_ids: list[str]) -> ConditionSet:
    """Clause-level conditions for any query; explicit image roles win for multi-image queries."""
    if len(reference_ids) > 1:
        roles = split_conditions(query_id, text, reference_ids)
        if roles.status == "ok":
            return roles
    if not reference_ids:
        return ambiguous(query_id, "no_reference_image", CLAUSE_SPLITTER_ID)
    if _UNSAFE_SCOPE.search(text):
        return ambiguous(query_id, "unsafe_scope_word", CLAUSE_SPLITTER_ID)
    clauses = _clauses(_FRAMING.sub("", text.strip()))
    if len(clauses) < 2:
        return ambiguous(query_id, "single_clause", CLAUSE_SPLITTER_ID)
    if len(clauses) > MAX_CLAUSES:
        return ambiguous(query_id, "too_many_clauses", CLAUSE_SPLITTER_ID)

    conditions = []
    for number, clause in enumerate(clauses, 1):
        if _INNER_NEGATION.search(clause):
            return ambiguous(query_id, "negated_statement", CLAUSE_SPLITTER_ID)
        removal = _REMOVAL.match(clause)
        if removal and not _NOT_A_REMOVAL.match(removal[1]) and not _RELATIVE.search(removal[1]):
            conditions.append(Condition(str(number), None, f"The image contains {removal[1].strip()}.", True, True))
        elif removal or _RELATIVE.search(clause):
            if len(reference_ids) > 1:
                return ambiguous(query_id, "relative_clause_without_image_role", CLAUSE_SPLITTER_ID)
            conditions.append(Condition(str(number), reference_ids[0], _sentence(clause), True, False))
        else:
            conditions.append(Condition(str(number), None, _sentence(clause), True, False))

    result = ConditionSet(query_id, "ok", "auto", CLAUSE_SPLITTER_ID, conditions)
    result.validate(reference_ids)
    return result


def splitter_for(cfg: dict) -> Callable[[str, str, list[str]], ConditionSet]:
    """Splitter named by `condition_scoring.splitter` (default: explicit image roles only)."""
    name = str((cfg.get("condition_scoring", {}) or {}).get("splitter", "explicit_roles"))
    if name not in SPLITTERS:
        raise ValueError(f"condition_scoring.splitter must be one of {SPLITTERS}, got {name!r}")
    return split_clauses if name == "clauses" else split_conditions
