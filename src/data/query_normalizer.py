"""Paraphrase-invariant & question-normalized query canonicalizer.

PinPoint contains 16.7% question-format queries (e.g., "Can you put black vertical
stripes on this?") and 6 paraphrases per base query. Canonicalizing conversational
wrappers reduces linguistic sensitivity (Ling. Sens.) without using external APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(slots=True)
class NormalizedQuery:
    raw_text: str
    canonical_text: str
    has_negation: bool
    is_swap_or_remove: bool
    is_question: bool
    removed_concepts: list[str]


class QueryNormalizer:
    """Deterministic, zero-API query normalizer for CIR modification instructions."""

    # Only the conversational wrapper and pure search verbs (find/show/get/give)
    # are stripped. Modification verbs (make/put/change/add/...) carry the edit
    # and are kept: "Can you make it red?" -> "Make it red", not "It red".
    _QUESTION_PREFIXES = (
        r"^(?:can|could|would|will) you (?:please )?(?:find|show|get|give)(?: me)?\s+",
        r"^(?:can|could|would|will) you (?:please )?",
        r"^(?:please )?(?:find|show|get|search for|look for)(?: me)?\s+(?:this (?:same )?(?:item|product|one|image|object|piece)\s+(?:but\s+|with\s+)?)?",
        r"^i(?:'m| am)?\s+(?:looking for|searching for|wanting)\s+(?:this (?:item|one)\s+(?:but\s+)?)?",
        r"^i\s+(?:want|need|would like)\s+(?:the\s+|this\s+)?",
        r"^what would this look like\s+(?:if\s+|with\s+)?",
        r"^do you have (?:something like )?this (?:item |one )?(?:but\s+|in\s+|with\s+)?",
    )

    _TRAILING_FLUFF = (
        r"\s+(?:on this(?:\s+one|\s+item)?|instead|please|for me)\??$",
        r"\?+$",
    )

    _NEGATION_PATTERNS = (
        r"\b(?:without|no|remove|removing|delete|drop|minus|lack(?:ing)?|exclude|excluding|not)\b",
        r"\b(?:không có|bỏ|xóa|loại bỏ|không)\b",
    )

    _SWAP_PATTERNS = (
        r"\b(?:change|swap|replace|switch|turn|convert|instead of|rather than|make it|in place of)\b",
        r"\b(?:đổi|thay|chuyển sang|thay vì)\b",
    )

    _REMOVE_CONCEPT_REGEX = re.compile(
        r"\b(?:without|remove|no|minus|instead of|rather than|bỏ|không có)\s+([a-zA-Z0-9\s\-]{2,30}?)(?=[,.?!]|$|\s+(?:and|with|but|in|instead|rather|or)\b)",
        flags=re.IGNORECASE,
    )

    def __init__(
        self,
        strip_conversational_prefix: bool = True,
        detect_negation_and_swap: bool = True,
        natural_references: bool = False,
    ) -> None:
        self.strip_conversational_prefix = strip_conversational_prefix
        self.detect_negation_and_swap = detect_negation_and_swap
        self.natural_references = natural_references
        self._prefix_regexes = [
            re.compile(p, flags=re.IGNORECASE) for p in self._QUESTION_PREFIXES
        ]
        self._trailing_regexes = [
            re.compile(p, flags=re.IGNORECASE) for p in self._TRAILING_FLUFF
        ]
        self._negation_regexes = [
            re.compile(p, flags=re.IGNORECASE) for p in self._NEGATION_PATTERNS
        ]
        self._swap_regexes = [
            re.compile(p, flags=re.IGNORECASE) for p in self._SWAP_PATTERNS
        ]

    def normalize(self, text: str) -> NormalizedQuery:
        raw = (text or "").strip()
        is_question = raw.endswith("?") or bool(
            re.match(r"^(?:can|could|would|do|does|is|are|what|where|which)\b", raw, re.I)
        )

        cleaned = re.sub(r"\s+", " ", raw)
        if self.natural_references:   # LoRA V11 never saw the [REF1] markers of MERIT
            cleaned = re.sub(r"\[REF(\d+)\]", r"image \1", cleaned)
        if self.strip_conversational_prefix:
            for rx in self._prefix_regexes:
                updated, n_subs = rx.subn("", cleaned)
                if n_subs and updated.strip():
                    cleaned = updated.strip()
                    break
            for rx in self._trailing_regexes:
                updated = rx.sub("", cleaned).strip()
                if updated:
                    cleaned = updated

        has_negation = False
        is_swap_or_remove = False
        removed_concepts: list[str] = []

        if self.detect_negation_and_swap:
            has_negation = any(rx.search(raw) for rx in self._negation_regexes)
            is_swap_or_remove = has_negation or any(
                rx.search(raw) for rx in self._swap_regexes
            )
            for match in self._REMOVE_CONCEPT_REGEX.finditer(raw):
                concept = match.group(1).strip(" .,?!")
                if concept:
                    removed_concepts.append(concept.lower())

        canonical = cleaned[0].upper() + cleaned[1:] if cleaned else raw
        return NormalizedQuery(
            raw_text=raw,
            canonical_text=canonical,
            has_negation=has_negation,
            is_swap_or_remove=is_swap_or_remove,
            is_question=is_question,
            removed_concepts=removed_concepts,
        )
