"""Deterministic checklist routing, evidence reconciliation and anchor audit."""
from __future__ import annotations

from collections import Counter

from external_source_conditions import FLAGS, verdict


def polarity(label: str | None) -> str | None:
    return "negative" if label=="hard_negative" else label


def reconcile(q: dict, attempts: list[dict]) -> dict:
    evidence = {}
    conflicts = []
    for s in q["conditions"]:
        sid = s["id"]
        values = [a["evidence"][sid] for a in attempts if a and a["valid"]]
        if not values:
            continue
        clear = [v for v in values if v[0] in ("P","F")]
        if len({v[0] for v in clear})>1:
            conflicts.append(sid)
            evidence[sid] = ["U","","conflicting observations"]
        else:
            evidence[sid] = (clear or values)[0]
    decision = verdict(q,evidence)
    if conflicts:
        decision.update(label="uncertain",verification_scope="partial")
    return dict(**decision,condition_evidence=evidence,conflicting_ids=conflicts)


def reliability(key: str, group: list[dict]) -> dict:
    gt = [p["visual_label"] for p in group if p["dataset_label"]=="positive"]
    hn = [polarity(p["visual_label"]) for p in group if p["dataset_label"]=="hard_negative"]
    verified = gt.count("positive")
    miss = any(polarity(label)=="negative" for label in gt)
    false_positive = "positive" in hn
    insufficient = "uncertain" in gt+hn
    if false_positive:
        level = "low" if miss and not verified else "conflict"
    elif insufficient:
        level = "insufficient"
    elif verified==len(gt):
        level = "high" if hn else "medium"
    elif verified and hn:
        level = "partial"
    elif miss:
        level = "conflict"
    else:
        level = "insufficient"
    return dict(query_id=key,query_reliability=level,any_gt_verified=bool(verified),
                all_gt_verified=verified==len(gt),verified_gt_count=verified,total_gt_count=len(gt),
                verified_hn_count=hn.count("negative"),total_hn_count=len(hn),
                insufficient_evidence=insufficient,anchor_conflict=miss or false_positive,**FLAGS)


def evaluate_all(config: dict, records: dict, *, blind: bool = False) -> tuple[list[dict],list[dict]]:
    labels = []
    reliability_rows = []
    for key,group in config["groups"].items():
        q = config["queries"][key]
        pixels = config["images"]
        repeated = Counter(pixels[p["candidate_id"]]["pixels"] for p in group)
        ref_pixels = {pixels[i]["pixels"] for i in q["reference_ids"]}
        current = []
        for p in group:
            pid = p["pair_id"]
            src,check,retry = [records.get((pid,stage)) for stage in ("source","checklist","retry")]
            rounds = [records.get((pid,stage)) for stage in ("retry_672","retry_896")]
            latest = next((r for r in reversed(rounds) if r and r["valid"]), None)
            # The pilot uses the last valid independent recheck. Retain disagreements for review.
            decision = reconcile(q,[src,check,retry,*rounds])
            if latest:
                conflicts = decision["conflicting_ids"]
                decision = reconcile(q,[latest])
                decision["conflicting_ids"] = conflicts
            visual = decision.pop("label")
            direct = p["direct_label"]
            source = src["label"] if src and src["valid"] else None
            checklist = check["label"] if check and check["valid"] else None
            if src and src["valid"]:
                status = "source_id"
            elif checklist:
                status = "checklist_fallback"
            elif direct:
                status = "direct_fallback" if src else "direct_only"
            else:
                status = "invalid" if src else "unjudged"
            disagreement = bool(source and direct and polarity(source)!=direct)
            unresolved = not latest and disagreement and (not checklist or polarity(checklist)!=polarity(visual))
            if unresolved and not blind:
                visual = "uncertain"
                decision["verification_scope"] = "partial"
            pixel = pixels[p["candidate_id"]]["pixels"]
            duplicate = repeated[pixel]>1 or pixel in ref_pixels
            reasons = []
            if duplicate:
                reasons.append("duplicate_pixels")
            if decision["conflicting_ids"]:
                reasons.append("evidence_conflict")
            if unresolved:
                reasons.append("unresolved_direct")
            if visual=="uncertain":
                reasons.extend(q["review_reasons"])
                reasons.extend(sorted({v[0] for v in decision["condition_evidence"].values() if v[0] in ("U","N","Z")}))
                if not reasons:
                    reasons.append(status)
            if latest:
                status = latest["stage"]
                retry = latest
            if any(rounds) and not (rounds[1] or rounds[0])["valid"]:
                reasons.append("invalid_retry")
            current.append(dict(**p,source=q["source"],split=q["split"],source_id_label=source,
                                checklist_label=checklist,retry_label=retry["label"] if retry and retry["valid"] else None,
                                visual_label=visual,judgment_status=status,direct_disagreement=disagreement,
                                review_reasons=reasons,duplicate_pixels=duplicate,**decision))
        rel = reliability(key,current)
        reliability_rows.append(rel)
        for row in current:
            official = row["dataset_label"]
            visual = row["visual_label"]
            reasons = row["review_reasons"]
            if official and polarity(official)!=polarity(visual):
                reasons.append("anchor_mismatch")
            quarantine = not official and (rel["anchor_conflict"] or rel["query_reliability"]=="insufficient")
            if quarantine:
                reasons.append("anchor_unreliable")
            if row["judgment_status"] in ("direct_only","direct_fallback"):
                reasons.append("direct_without_verified_evidence")
            proposed = official or ("uncertain" if quarantine or row["duplicate_pixels"] else visual)
            row.update(proposed_label=proposed,query_reliability=rel["query_reliability"],
                       anchor_conflict=rel["anchor_conflict"],manual_review=bool(reasons),
                       exclude_from_negative=bool(reasons) or polarity(proposed)!="negative",
                       fallback_label=row["direct_label"] if row["judgment_status"].startswith("direct_") else None)
            labels.append(row)
    return labels,reliability_rows


def retry_targets(config: dict, labels: list[dict], records: dict, stage: str) -> dict[str, list[str]]:
    """Route on blind decisions before official labels are restored. Never pass reasons to the VLM."""
    # Reconciliation may mark a negative checklist uncertain after a Source-ID conflict.
    def decision(p: dict) -> str | None:
        for field in ("visual_label", "retry_label", "checklist_label"):
            label = polarity(p[field])
            if label in ("positive", "negative"):
                return label
            if field == "retry_label" and label is not None:
                break
        return None

    missed = {p["query_id"] for p in labels
              if p["dataset_label"] == "positive" and decision(p) == "negative"}
    targets = {}
    for p in labels:
        pid, key = p["pair_id"], p["query_id"]
        if (pid, stage) in records:
            continue
        # A historical 896 px call counts towards the two-attempt cap.
        if stage == "retry_672" and (pid, "retry") in records:
            continue
        prior = next((records[pid, s] for s in ("retry_672", "retry", "checklist", "source")
                      if (pid, s) in records), None)
        reasons = []
        if not prior or not prior["valid"]:
            reasons.append("invalid")
        if key in missed and decision(p) == "negative":
            reasons.append("missed_gt_group")
        if p["dataset_label"] == "hard_negative" and decision(p) == "positive":
            reasons.append("false_positive_hn")
        if prior and prior["valid"]:
            for cond in config["queries"][key]["conditions"]:
                if cond["requirement_type"] == "mandatory" and cond["visibility"] != "NON_VISUAL":
                    code = prior["evidence"][cond["id"]][0]
                    if code in ("U", "Z") and code not in reasons:
                        reasons.append(code)
        if reasons:
            targets[pid] = reasons
    return targets


def route(q: dict, p: dict, src: dict) -> int | None:
    if not any(s["visibility"]!="NON_VISUAL" and s["requirement_type"]=="mandatory" for s in q["conditions"]):
        return None
    if not src["valid"]:
        return 0 if p["dataset_label"] else 1 if not p["direct_label"] else 3
    statuses = [src["evidence"][s["id"]] for s in q["conditions"]
                if s["visibility"]!="NON_VISUAL" and s["requirement_type"]=="mandatory"]
    if p["dataset_label"] and polarity(p["source_id_label"]) in {"positive","negative"} and polarity(p["source_id_label"])!=polarity(p["dataset_label"]):
        return 0
    if any(v[0]=="Z" for v in statuses):
        return 1
    if all(v[0] in ("P","N") for v in statuses) and p["source_id_label"]=="uncertain":
        return None
    if p["direct_disagreement"]:
        return 2
    if p["anchor_conflict"] and not p["dataset_label"] and p["source_id_label"]!="uncertain":
        return 4
    if any(v[0]=="U" and "occlud" not in v[2].lower() for v in statuses):
        return 5
    return None


def zoom(q: dict, check: dict) -> bool:
    return check["valid"] and any(
        s["visibility"]!="NON_VISUAL" and s["requirement_type"]=="mandatory"
        and check["evidence"][s["id"]][0]=="Z"
        and not any(word in check["evidence"][s["id"]][2].lower() for word in ("hidden","occlud","covered"))
        for s in q["conditions"])
