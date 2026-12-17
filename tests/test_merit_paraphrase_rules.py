from __future__ import annotations

import runpy
import unittest
from collections import Counter
from pathlib import Path

# The installed Kaggle SDK shadows the local directory of notebook builders.
rules = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kaggle/merit_paraphrase_rules.py"))
checked_reference = rules["checked_reference"]
fidelity_warnings = rules["fidelity_warnings"]
redistribute_styles = rules["redistribute_styles"]


class MeritParaphraseTests(unittest.TestCase):
    def test_only_new_keywords_change(self) -> None:
        rows = [{"id": str(i), "style": "keywords"} for i in range(45)]
        rows.extend([{"id": "old", "style": "keywords", "candidate": "fixed"},
                     {"id": "other", "style": "minimal"}])
        reversed_rows = [r.copy() for r in reversed(rows)]
        redistribute_styles(rows)
        redistribute_styles(reversed_rows)
        self.assertEqual(rows, reversed_rows[::-1])
        self.assertEqual(Counter(r["style"] for r in rows[:45]),
                         {"imperative": 20, "conversational": 15, "question": 10})
        self.assertEqual(rows[-2]["style"], "keywords")
        self.assertEqual(rows[-1]["style"], "minimal")

    def test_metadata_only(self) -> None:
        text = "Color of [REF1] and style of [REF2]"
        for value in ("REF1", "[REF1]"):
            self.assertEqual(checked_reference(value, "Color of [REF1]", text), "[REF1]")
        self.assertEqual(checked_reference("", "Color", text), "")
        for value, quote in [("REF1", "Color of REF1"), ("REF2", "Color of [REF1]"),
                             ("REF1", "Size of [REF1]"), ("REF1", "Color of [REF10]"),
                             ("ref1", "Color of [REF1]")]:
            with self.subTest(value=value, quote=quote), self.assertRaises(ValueError):
                checked_reference(value, quote, text)

    def test_risky_changes(self) -> None:
        for source, candidate in [
            ("product of cloth", "A piece of cloth with sleeves"),
            ("product of cloth", "A fabric in blue"),
            ("same assembly required as [REF1]", "requiring assembly like [REF1]"),
            ("same assembly required as [REF1]", "same assembly status as [REF1]"),
            ("same shoe type as [REF2]", "style of [REF2] and a closure type"),
            ("same pattern/print as [REF1]", "material of [REF1]"),
            ("marble pattern", "marble table"),
            ("slightly darker", "darker"), ("more fitted", "fitted"),
            ("less blue", "blue"), ("different color", "color"),
            ("without pockets", "with pockets"), ("same style", "a stylish item"),
            ("a red chair", "Keywords: red, chair"),
        ]:
            with self.subTest(candidate=candidate):
                self.assertTrue(fidelity_warnings(source, candidate))

    def test_supported_equivalents(self) -> None:
        for source, candidate in [
            ("product of cloth", "A garment made from textured fabric"),
            ("same assembly required as [REF1]", "Match the assembly requirements of [REF1]"),
            ("same shoe type as [REF2]", "Shoes of the same type as [REF2]"),
            ("slightly larger without pockets", "A little larger and pocket-free"),
            ("same pattern/print as [REF1]", "[REF1]’s print"),
        ]:
            with self.subTest(candidate=candidate):
                self.assertEqual(fidelity_warnings(source, candidate), [])
