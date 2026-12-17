"""CPU checks shared by the offline MERIT notebook and its regression tests."""

from __future__ import annotations

import random
import re


def redistribute_styles(rows: list[dict]) -> None:
    """Reassign only the 45 retired slots in the fixed new300 cohort."""
    retired = sorted(
        (r for r in rows if "candidate" not in r and r["style"] == "keywords"),
        key=lambda r: r["id"],
    )
    replacements = ["imperative"] * 20 + ["conversational"] * 15 + ["question"] * 10
    random.Random(419).shuffle(replacements)
    if len(retired) != len(replacements):
        raise ValueError("Expected 45 new300 slots to redistribute")
    for row, style in zip(retired, replacements, strict=True):
        row["style"] = style


def checked_reference(value: str, quote: str, text: str) -> str:
    """Normalize the model's metadata only. Never modify the quoted query."""
    if not value:
        return ""
    if re.fullmatch(r"REF[1-9]\d*", value):
        value = f"[{value}]"
    if not (re.fullmatch(r"\[REF[1-9]\d*\]", value) and value in quote and quote in text):
        raise ValueError("Use [REF1] etc. verbatim in both reference and its exact span, or empty for unbound.")
    return value


FIDELITY = """
For garments in the cloth category use 'garment' or 'clothing item'. Never change
the target to a piece of cloth or fabric. Fabric is fine as a material.
Keep slightly, more, less, same, different and without or precise equivalents,
preserving direction, degree, polarity and scope. Name every bound attribute.
Do not exchange pattern/print with material, product type with style, or assembly
requirements with assembly status. Keep whether assembly is required open when
matching a reference. Do not assume it requires assembly. Keep all counts,
locations, finishes and packaging explicit. Do not narrow gold to jewelry.
"""


def fidelity_warnings(source: str, candidate: str) -> list[str]:
    """Flag risks for repair or review. A lexical warning is not a semantic verdict."""
    s, c = source.casefold(), candidate.casefold()
    warnings: list[str] = []
    if re.match(r"\s*keywords?\s*:", c):
        warnings.append("Use a natural phrase or sentence instead of a keyword list.")
    if "product of cloth" in s and (
        re.search(r"\bpieces? of cloth\b", c)
        or not re.search(r"\b(?:garments?|clothing|apparel|clothes|cloth|outfits?)\b", c)
    ):
        warnings.append("Preserve the garment category, not a piece of fabric.")
    if "product of gold" in s and re.search(r"\bjewell?ery\b", c) and "jewel" not in s:
        warnings.append("Keep the gold category without narrowing it to jewelry.")
    if "assembly required" in s and not re.search(
        r"\b(?:assembly (?:requirements?|required|needs?)|whether .{0,35}assembly|"
        r"same (?:need for assembly|assembly as)|requires? the same assembly)\b", c
    ):
        warnings.append("Match whether assembly is required, not its current state or a fixed yes.")
    for original, allowed in (
        ("slightly", r"slightly|a little|a bit|marginally|somewhat"),
        ("more", r"more"),
        ("less", r"less"),
        ("different", r"different|differing|distinct|differs?|varied"),
        ("without", r"without|no|free|lacks?|lacking|excluding|excludes?"),
        ("same", r"same|match\w*|identical|like|as|from|of|share\w*|sharing|\[ref\d+\]['’]s"),
        ("pattern/print", r"pattern\w*|print\w*|motif\w*"),
        ("material", r"material\w*|fabric\w*|made|construction"),
        ("style", r"style\w*|styling|stylistically"),
        ("marble pattern", r"pattern\w*|marbled|marble.look|marble.effect"),
        ("number of drawers", r"number of drawers|drawer count|as many drawers"),
        ("protective packaging", r"packag\w*|wrapp\w*|packed"),
    ):
        if re.search(rf"\b{original}\b", s) and not re.search(rf"(?<!\w)(?:{allowed})(?!\w)", c):
            warnings.append(f"Preserve the explicit condition '{original}' and its scope.")
    # A second attribute (e.g. closure type) cannot stand in for product type.
    for item in ("shoe", "product", "bag", "chair", "table"):
        if f"same {item} type" in s and not re.search(
            r"(?<!closure )(?<!arm )(?<!back )(?<!collar )(?<!strap )(?<!sleeve )"
            r"(?<!movement )\b(type|kind|category)\b", c
        ):
            warnings.append(f"Preserve {item} type, not style.")
    return warnings
