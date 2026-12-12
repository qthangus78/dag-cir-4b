"""Conservative deterministic condition extraction for the shared Qwen pipeline."""

from __future__ import annotations

import re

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
