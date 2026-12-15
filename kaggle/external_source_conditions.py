"""CPU condition parsing and evidence checks for blind external CIR review."""
from __future__ import annotations

import json
import re

from cir_candidate_judge import CUES, decode, judge_label

FLAGS = dict(train_eligible=False, valid_for_submission=False, fallback_mode=False)
PRODUCT = re.compile(r"<Product (\d)>.*?</Product \1>", re.S)
NUMBER = re.compile(r"(?<!\d)(\d+)[.)](?!\d)")
EXAMPLE = re.compile(r"\b(?:such as|for example|e\.g\.|for instance|like a)\s+", re.I)
SUBJECTIVE = re.compile(r"(?:(?:more|very|a|an|and|look|feel|be|to|make|it|is|for|giving|the|style|design|with|of|appearance|overall|or|modern|stylish|sleek|casual|elegant|sophisticated|beautiful|trendy|nice|unique|attractive|fashionable|bold|eye-catching|feminine|look|chic|fitted-looking|better)\b[\s,.-]*)+", re.I)
HIDDEN = re.compile(r"\b(?:water[- ]?(?:proof|resistan\w*)|assembly required|interior features|insole material|stretch|durability|breathab\w+|internal|occasion|comfort|capacity)\b", re.I)
LIMITED = re.compile(r"\b(?:material|leather|silk|cotton|fabric|features|movement|location|size|fit|brand|inseam|width|compartments|texture|wool|linen|denim|metal|wood|plastic|comfortable)\b", re.I)
ATTR = re.compile(r"\b(?:sleeves?|neckline|neck|collar|hem|logo|print|pattern|waist|stripes?|pockets?|color|length|buttons?|fabric|design|fit|style|straps?|belt|skirt|shape|texture|shade)\b", re.I)


def preprocess(q: dict) -> dict:
    text, refs = q["modification_text"], q["reference_ids"]
    parts = []
    errors = []

    def add(start: int, end: int, ref: int | None = 1, attr: str = "", kind: str = "mandatory") -> None:
        span = text[start:end].strip(" \n\t,;.")
        if not span:
            errors.append("empty_span")
            return
        start = text.index(span, start, end)
        mapped = bool(attr)
        subject = q["category"]
        target = attr or span
        if not mapped and kind == "mandatory" and SUBJECTIVE.fullmatch(span):
            kind = "subjective"
        visibility = "NON_VISUAL" if HIDDEN.search(target) else (
            "CONDITIONAL" if LIMITED.search(target) or kind == "subjective" else "VISUAL")
        preserve = mapped or bool(re.search(r"\b(?:same|keep|remain|retain|unchanged|preserve)\b", span, re.I))
        comparison = preserve or bool(CUES["comparison"].search(span) or re.search(
            r"\b(?:change|replace|remove|add|shorten\w*|lengthen\w*|lighter|tighter|looser|different|similar|from)\b", span, re.I))
        match = ATTR.search(span)
        parts.append(dict(id=f"s{len(parts)+1}", source_span=span, offsets=[start, start+len(span)],
                          reference_index=ref, reference_id=refs[ref-1] if ref and ref<=len(refs) else None,
                          operation="PRESERVE" if preserve else "EDIT", subject=subject,
                          attribute=attr or (match[0] if match else span), mapped=mapped,
                          logic=["AND"] + [op for op, cue in (("OR", "alternative"), ("NOT", "negation"))
                                           if CUES[cue].search(target)],
                          requirement_type=kind, visibility=visibility, comparison=comparison and ref is not None))

    def clause(start: int, end: int, ref: int | None = 1) -> None:
        # Keep alternatives and negation within their original predicate.
        example = EXAMPLE.search(text, start, end)
        stop = example.start() if example else end
        body = text[start:stop]
        if q["source"] == "FashionIQ":
            separator = r"\s+and\s+|,\s*(?=(?:has|is|with|no|without|more|less)\b)"
            if CUES["alternative"].search(body) or CUES["negation"].search(body):
                separator = r"\s+and\s+(?=(?:is|has|with|without|more|less|looks)\b)"
        else:
            separator = r"\s+and\s+(?=(?:add|change|remove|ensure|adjust|make|replace|keep|modify)\b)|,\s*(?=giving it a )"
        if m := re.search(separator, body, re.I):
            add(start, start + m.start(), ref)
            start += m.end()
            # Handle any remaining requests relative to the new start.
            clause(start, end, ref)
            return
        add(start, stop, ref)
        if example:
            add(stop, end, ref, kind="example")

    if q["source"] == "MERIT":
        matches = list(PRODUCT.finditer(text))
        if [int(m[1]) for m in matches] != list(range(1, len(refs)+1)):
            errors.append("reference_order")
        last = 0
        for i, m in enumerate(matches, 1):
            attribute = re.search(r"same (.+?) (?:as in|with|as) $", text[last:m.start()])
            if not attribute:
                errors.append("reference_mapping")
                break
            add(last, m.start()+len(f"<Product {i}>"), i, attribute[1])
            last = m.end()
        if last and text[last:].strip(" ,."):
            clause(last, len(text), None)
    elif q["source"] == "M-FashionIQ":
        numbers = list(NUMBER.finditer(text))
        if not numbers or [int(m[1]) for m in numbers] != list(range(1, len(numbers)+1)):
            errors.append("numbering")
        for i, m in enumerate(numbers):
            clause(m.end(), numbers[i+1].start() if i+1 < len(numbers) else len(text))
    else:
        clause(0, len(text))
    if not parts or errors:
        add(0, len(text), 1 if len(refs)==1 else None)
    return dict(query_id=q["query_id"], source=q["source"], split=q["split"], reference_ids=refs,
                modification=text, conditions=parts, review_reasons=errors, **FLAGS)


WEAK = re.compile(r"\b(?:unsure|unclear|uncertain|uncertainly|hidden|occluded|unseen|not (?:visible|seen|found|located|clear|sure|verifiable)|cannot|can't|hard to|possibly|maybe|probably|appears to|unknown|too small|blurry|indistinct)\b", re.I)
EMPTY = re.compile(r"(?:n/?a|none|null|yes|no|pass|fail|absent|missing|match(?:es)?|different|same|not present|no evidence|not applicable|[-?]+)", re.I)


def validate(q: dict, raw: str, finish: str) -> dict:
    evidence = {}
    errors = []
    try:
        output = decode(raw)
        if finish != "stop":
            raise ValueError("truncated")
        if output.keys() != {s["id"] for s in q["conditions"]}:
            raise ValueError("source_ids")
        for s in q["conditions"]:
            sid = s["id"]
            row = output[sid]
            if not isinstance(row, list) or len(row)!=3 or not all(isinstance(v, str) for v in row):
                raise ValueError("schema")
            code, ref, cand = (v.strip() for v in row)
            if code not in {"P", "F", "U", "Z", "N"}:
                raise ValueError("status")
            expected = s["reference_index"]
            tags = re.findall(r"\b(?:R|Product\s*)(\d+)\b", ref, re.I)
            if tags and any(int(t)!=expected for t in tags):
                errors.append("wrong_reference:"+sid)
            if s["visibility"]=="NON_VISUAL" and code!="N":
                errors.append("non_visual:"+sid)
            if not cand:
                errors.append("empty_evidence:"+sid)
            if code in {"P", "F"}:
                observations = [cand]
                if s["comparison"]:
                    observations.append(re.sub(r"^(?:R|Product\s*)\d+\s*[:,-]?\s*", "", ref, flags=re.I))
                    if s["mapped"] and not tags:
                        errors.append("untagged_reference:"+sid)
                if any(len(v)<3 or EMPTY.fullmatch(v) or WEAK.search(v) for v in observations):
                    errors.append("weak_evidence:"+sid)
                if code=="F" and re.match(r"^(?:no\b|missing\b|absent\b|lacks?\b|without\b|does not have\b)", cand, re.I) and len(cand.split())<5:
                    errors.append("absence_only:"+sid)
                if code=="F" and "OR" in s["logic"] and not re.search(r"\b(?:neither|nor|both|or|instead)\b|[,;/]", cand, re.I):
                    errors.append("alternatives_unresolved:"+sid)
                if code=="F" and s["operation"]=="PRESERVE" and observations[-1].casefold()==cand.casefold():
                    errors.append("contradiction:"+sid)
            evidence[sid] = [code, ref, cand]
    except (ValueError, TypeError) as exc:
        errors.append(str(exc)[:100])
    return dict(valid=not errors, errors=errors, evidence=evidence)


def validate_retry(q: dict, raw: str, finish: str, *, normalize_merit: bool = False) -> dict:
    """Normalize explicit candidate-only shorthand without inventing observations."""
    if finish != "stop":
        return validate(q, raw, finish)
    try:
        parsed = decode(raw)
    except (ValueError, TypeError):
        return validate(q, raw, finish)
    repaired = []
    ignored_refs = []
    errors = []
    for condition in q["conditions"]:
        sid = condition["id"]
        row = parsed.get(sid)
        if not isinstance(row, list) or not all(isinstance(v, str) for v in row):
            continue
        if len(row) == 2 and not condition["comparison"] and condition["operation"] != "PRESERVE":
            if re.match(r"^\s*Candidate\s*:", row[1], re.I) and not re.search(r"\b(?:R|Product\s*)\d+\b", row[1], re.I):
                row.insert(1, "")
                repaired.append(sid)
        if len(row) == 3:
            # Only drop surplus context for an absolute MERIT edit. The raw
            # checkpoint retains it. Never infer a candidate from a reference.
            if (normalize_merit and q["source"] == "MERIT"
                    and condition["operation"] == "EDIT" and not condition["comparison"]
                    and not condition["mapped"] and condition["reference_index"] is None
                    and condition["reference_id"] is None
                    and not re.search(r"\b(?:same|similar|different|than|from|instead of|compared|matching|other|either|both|products?|references?)\b",
                                      condition["source_span"], re.I)
                    and re.match(r"^\s*(?:R|Product\s*)\d+\s*:", row[1], re.I)
                    and not re.search(r"\b(?:candidate|observation)\b", row[1], re.I)
                    and re.match(r"^\s*Candidate\s*:", row[2], re.I)
                    and not re.search(r"\b(?:(?:R|Product\s*)\d+|references?|same|similar|different|than|compared)\b",
                                      row[2], re.I)):
                row[1] = ""
                ignored_refs.append(sid)
            row[2] = re.sub(r"^\s*Candidate\s*:\s*", "", row[2], flags=re.I)
            if (row[2].strip().lower() == "candidate observation"
                    or re.fullmatch(r"R\d+:\s*observation", row[1].strip(), re.I)):
                errors.append("placeholder:"+sid)
    result = validate(q, json.dumps(parsed), finish)
    if repaired:
        result["normalized_ids"] = repaired
    if ignored_refs:
        result["ignored_reference_ids"] = ignored_refs
    if errors:
        result["errors"].extend(errors)
        result["valid"] = False
    return result


def verdict(q: dict, evidence: dict) -> dict:
    checks = []
    passed = []
    for s in q["conditions"]:
        if s["requirement_type"]!="mandatory":
            continue
        code, ref, cand = evidence.get(s["id"], ["U", "", ""])
        status = {"P":"pass", "F":"fail"}.get(code, "uncertain") if s["visibility"]!="NON_VISUAL" else "uncertain"
        if status=="pass":
            passed.append(cand)
        checks.append(dict(id=s["id"], status=status, localized=bool(ATTR.search(s["attribute"]) or s["mapped"])))
    main = dict(near_match=len(passed)>=2, similarity_evidence=" | ".join(passed))
    logic = {"all":[s["id"] for s in checks]}
    label = judge_label(main, checks, logic, bool(q["review_reasons"]) or not checks)
    scope = "full" if checks and all(c["status"]!="uncertain" for c in checks) and not q["review_reasons"] else "partial"
    return dict(label=label, verification_scope=scope, similarity_evidence=main["similarity_evidence"])
