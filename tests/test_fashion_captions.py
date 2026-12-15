from __future__ import annotations

import unittest

from scripts.import_fashion_cir import Pair, merge_fashion_captions, query


class TestFashionCaptions(unittest.TestCase):
    def test_deduplicates_whole_clauses_in_first_seen_order(self) -> None:
        cases = [
            ("is darker", "is darker", "is darker"),
            ("is brown", "Is brown and less bright", "is brown and less bright"),
            ("is shorter and purple", "is purple and shorter", "is shorter and purple"),
            ("is longer and has a V neck", "is longer and darker", "is longer and has a V neck and darker"),
            ("has longer sleeves and is tighter", "has longer sleeves and is brighter colored",
             "has longer sleeves and is tighter and is brighter colored"),
            ("Is Dark Blue", "dark   blue. AND shiny", "Is Dark Blue and shiny"),
            ("has straps", " and is red", "has straps and is red"),
            ("is blue and and sleeveless", "is solid blue", "is blue and sleeveless and is solid blue"),
        ]
        for first, second, expected in cases:
            with self.subTest(first=first, second=second):
                self.assertEqual(merge_fashion_captions((first, second)), expected)

    def test_preserves_distinct_phrases(self) -> None:
        for captions in [
            ("longer sleeves", "longer dress"),
            ("sleeveless", "has no sleeves"),
            ("is black", "is not black"),
            ("has a waistband", "is sandy"),
        ]:
            with self.subTest(captions=captions):
                self.assertEqual(merge_fashion_captions(captions), " and ".join(captions))

    def test_original_and_mmt_export_only_the_selected_caption(self) -> None:
        pair = Pair("ref", "target", ("is longer", "is lighter and longer"), "Keep  this and this.")
        for split in ("train", "val"):
            original = query(pair, "dress", split, use_mmt=False)
            mmt = query(pair, "dress", split, use_mmt=True)
            self.assertEqual(original["caption"], "is longer and is lighter")
            self.assertEqual(mmt["caption"], pair.mmt)
            for row in (original, mmt):
                self.assertNotIn("released_captions", row)

    def test_empty_annotations_fail_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            merge_fashion_captions((" ", "..."))
