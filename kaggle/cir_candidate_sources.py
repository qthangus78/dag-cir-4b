"""Bind candidate-judge conditions to verified text or reference-image evidence."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

from cir_candidate_judge import OBSTRUCTIONS, STATUSES, decode, has_any, logic_ids, parse_main, cues
from cir_labels_core import digest


SOURCE_PROMPT = """Judge the candidate against the reference image and verbatim modification. Treat
source_options as an index into that modification. Inspect every mandatory detail, including counts,
directions, absences, comparisons and alternatives. Every required source ID must be represented;
use separate checks for distinct details even when they share an ID. Select a supplied source_id.
For written EDIT or PRESERVE use source_kind "text". Never return source_span. For implicit
PRESERVE use source_kind "reference_image" only when the chosen source gives a reference_group or
reference_subject. Copy it as subject. Check continuity of that group or subject with observations
from both images. Do not make an incidental color, pose or other trait mandatory. For example, "Add more
animals." can require retaining the existing animal group, without requiring white plumage.
Return only JSON. Every check MUST contain id (c1, c2, ...), kind (edit or preserve), source_kind,
source_id, status (pass, fail or uncertain), evidence (candidate observation), subject (object name
or "" for a scene/framing check), and localized (the JSON boolean true or false). Also include
reference_evidence for a reference_image check or a comparison to the reference. Use pass for the
top-level edit or preserve summary when that kind is absent. With a requested red dog collar,
the same dog wearing a clearly visible blue collar is status:"fail", localized:true. Changing
the whole scene to outdoors is a broad check and can be localized:false. Choose localized and
status independently from the evidence for each check. Mark uncertain if evidence is unclear.
Use obstruction only for small, occluded, indistinct or other. Use comparison_subjects with the two
plain object names for a relation. For actual alternatives include logic using an ID, {"all":[...]}
or {"any":[...]}, with each check exactly once. Otherwise omit logic. If it is a near match, include
near_match:true and similarity_evidence describing the similar subject or scene.
Example outer structure: {"edit":"fail","preserve":"pass","checks":[{"id":"c1","kind":"edit",
"source_kind":"text","source_id":"the supplied ID","status":"fail","evidence":"Visible blue collar",
"subject":"dog","localized":true}]}"""

ACTIONS = r"(?:add|change|exclude|have|include|keep|make|move|place|remove|replace|retain|show|turn|use)"
CLAUSE_BREAK = re.compile(rf";\s*|(?<=[.!?])\s+|(?:,?\s+and\s+|,\s*)(?={ACTIONS}\b)", re.I)
GROUP = re.compile(r"\b(?:add(?:ing)?|include|show|have)\s+"
                   r"(?:(?:some|\d+|one|two|three|four|five|six)\s+)?(?:more|extra|additional)\s+"
                   r"([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2})(?=\s*(?:[.,;!?]|$))", re.I)
SUBJECT = re.compile(r"\bchange\s+(?:the\s+)?(?:colou?r|size|pose|position|direction|orientation)\s+of\s+"
                     r"(?:the|this|that)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,3})"
                     r"(?=\s*(?:to\b|from\b|[.,;!?]|$))", re.I)
WORDS = re.compile(r"\b\w+\b")
CONNECTIVES = {"and", "then"}


def reference_target(span: str) -> dict[str, str]:
    if group := GROUP.search(span):
        first = group[1].split()[0].casefold()
        if not first.endswith("ing") and first not in {"of", "in", "than", "like", "as", "on"}:
            return {"reference_group": group[1]}
    if subject := SUBJECT.search(span):
        return {"reference_subject": subject[1]}
    return {}


def source_words(text: str, start: int, end: int) -> set[int]:
    return {match.start() for match in WORDS.finditer(text, start, end)
            if match.group().casefold() not in CONNECTIVES}


def source_options(query_id: str, text: str, graph: dict | None = None) -> list[dict]:
    """Prefer audited quotes where they cover a clause, and retain its full wording otherwise."""
    quotes = []
    if graph and graph.get("status") == "approved" and (graph.get("base_query_id"), graph.get("modification")) == (query_id, text):
        for item in (graph.get("checklist") or {}).get("requirements", []):
            quote = item.get("quote")
            if isinstance(quote, str) and quote.strip() and text.count(quote) == 1:
                start = text.index(quote)
                quotes.append((start, start + len(quote)))

    endpoints = [(match.start(), match.end()) for match in CLAUSE_BREAK.finditer(text)]
    starts, ends = [0, *(end for _, end in endpoints)], [*(start for start, _ in endpoints), len(text)]
    required = set()
    for start, end in zip(starts, ends, strict=True):
        while start < end and text[start].isspace():
            start += 1
        while start < end and text[end - 1].isspace():
            end -= 1
        words = source_words(text, start, end)
        if not words:
            continue
        within = {(a, b) for a, b in quotes if start <= a < b <= end}
        graph_words = set().union(*(source_words(text, a, b) for a, b in within))
        required.update(within if words <= graph_words else {(start, end)})

    suffix = digest(query_id)[:8]
    entries = []
    for index, (start, end) in enumerate(sorted(required | set(quotes)), 1):
        span = text[start:end]
        item = {"source_id": f"s{index}_{suffix}", "quote": span, "start": start, "end": end,
                "required": (start, end) in required, "origin": "verified_graph" if (start, end) in quotes else "clause"}
        item.update(reference_target(span))
        entries.append(item)
    verify_sources(query_id, text, entries)
    return entries


def verify_sources(query_id: str, text: str, entries: list[dict]) -> None:
    ids = set()
    covered = set()
    for index, row in enumerate(entries, 1):
        start, end = row["start"], row["end"]
        sid = row["source_id"]
        if (sid != f"s{index}_{digest(query_id)[:8]}" or sid in ids or not 0 <= start < end <= len(text)
                or text[start:end] != row["quote"] or not row["quote"].strip()):
            raise ValueError(f"Invalid source option for {query_id}: {sid}")
        ids.add(sid)
        if row["required"]:
            covered.update(source_words(text, start, end))
    if not covered or not source_words(text, 0, len(text)) <= covered:
        raise ValueError(f"Uncovered modification text for {query_id}")


@dataclass(slots=True)
class ValidationIssues:
    """Collect independent field failures per response, retaining the check paths for retry."""

    items: list[dict[str, str]] = field(default_factory=list)

    def add(self, condition: bool, path: str, code: str) -> None:
        if condition:
            field_name = re.sub(r"\[\d+\]", "", path.rsplit(".", 1)[-1])
            self.items.append({"path": path, "field": field_name, "code": code})


def evidence_issues(row: dict, path: str, issues: ValidationIssues) -> None:
    prefix = f"{path}." if path else ""
    issues.add(type(row.get("localized")) is not bool, prefix + "localized",
               "missing" if "localized" not in row else "expected_boolean")
    issues.add(row.get("status") not in tuple(STATUSES), prefix + "status", "expected_pass_fail_or_uncertain")
    issues.add(not isinstance(row.get("evidence"), str), prefix + "evidence", "expected_string")
    for key in ("reference_evidence", "candidate_evidence"):
        issues.add(key in row and not isinstance(row[key], str), prefix + key, "expected_string")


def check_issues(row: dict, path: str, issues: ValidationIssues) -> None:
    evidence_issues(row, path, issues)
    cid = row.get("id")
    issues.add(not isinstance(cid, str) or not re.fullmatch(r"c[1-9]\d*", cid), path + ".id", "invalid_check_id")
    issues.add(row.get("kind") not in ("edit", "preserve"), path + ".kind", "expected_edit_or_preserve")
    issues.add(not isinstance(row.get("subject"), str), path + ".subject", "expected_string")
    issues.add(row.get("obstruction", "none") not in tuple(OBSTRUCTIONS), path + ".obstruction", "invalid_obstruction")
    compared = row.get("comparison_subjects", [])
    issues.add(not isinstance(compared, list) or len(compared) > 2 or any(not isinstance(x, str) for x in compared),
               path + ".comparison_subjects", "expected_at_most_two_names")


def inspect_sourced_main(raw: str, modification: str, entries: list[dict]) -> tuple[dict | None, list[dict]]:
    obj = decode(raw)
    issues = ValidationIssues()
    by_id = {row["source_id"]: row for row in entries}
    checks = obj.get("checks")
    for key in ("edit", "preserve"):
        issues.add(obj.get(key) not in tuple(STATUSES), key, "expected_pass_fail_or_uncertain")
    near = obj.get("near_match", False)
    similarity = obj.get("similarity_evidence", "")
    issues.add(type(near) is not bool, "near_match", "expected_boolean")
    issues.add(not isinstance(similarity, str) or (near is True and not similarity.strip()),
               "similarity_evidence", "expected_observation_for_near_match")
    if not isinstance(checks, list) or not 1 <= len(checks) <= 32:
        issues.add(True, "checks", "expected_1_to_32_conditions")
        checks = checks if isinstance(checks, list) else []
    normalized, ids, text_sources = [], [], set()
    for index, row in enumerate(checks):
        path = f"checks[{index}]"
        if not isinstance(row, dict):
            issues.add(True, path, "expected_object")
            continue
        check_issues(row, path, issues)
        cid = row.get("id")
        if isinstance(cid, str):
            issues.add(cid in ids, path + ".id", "duplicate_check_id")
            ids.append(cid)
        sid = row.get("source_id")
        source = by_id.get(sid) if isinstance(sid, str) else None
        issues.add(source is None, path + ".source_id",
                   "missing" if "source_id" not in row else "unknown_for_query")
        kind = row.get("source_kind")
        issues.add(kind not in ("text", "reference_image"), path + ".source_kind", "expected_text_or_reference_image")
        issues.add("source_span" in row, path + ".source_span", "derived_from_source_id")
        if kind == "text" and source is not None:
            text_sources.add(sid)
        if kind == "reference_image":
            issues.add(row.get("kind") != "preserve", path + ".kind", "reference_image_requires_preserve")
            reference_target = (source.get("reference_group") or source.get("reference_subject")) if source else None
            issues.add(not reference_target, path + ".source_id", "missing_reference_preserve_basis")
            issues.add(bool(reference_target) and row.get("subject") != reference_target, path + ".subject",
                       "expected_indexed_reference_subject")
            evidence = row.get("reference_evidence")
            issues.add(not isinstance(evidence, str) or not evidence.strip(),
                       path + ".reference_evidence", "missing_reference_observation")
        if source is not None:
            normalized.append({**row, "source_span": source["quote"]})

    covered = set().union(*(source_words(modification, by_id[sid]["start"], by_id[sid]["end"])
                            for sid in text_sources))
    for row in entries:
        issues.add(row["required"] and not source_words(modification, row["start"], row["end"]) <= covered,
                   "checks.source_id", f"uncovered_required_source:{row['source_id']}")
    if "logic" in obj:
        try:
            logic = obj["logic"]
            issues.add(sorted(logic_ids(logic)) != sorted(set(ids)), "logic", "invalid_check_coverage")
            issues.add(has_any(logic) and not any(cue.kind == "alternative" for cue in cues(modification)),
                       "logic", "alternative_not_in_source")
        except ValueError:
            issues.add(True, "logic", "invalid_expression")
    if issues.items:
        return None, issues.items
    result = parse_main(json.dumps({**obj, "checks": normalized}, ensure_ascii=False), modification)
    for check in result["checks"]:
        if check["source_kind"] == "reference_image":
            check["anchor_span"] = check.pop("source_span")
            check["source_span"] = ""
    return result, []
