from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.check_merit_gallery import compare
from scripts.import_merit_cir import Row, make_bundle, publish, write_json
from scripts.import_merit_multi import select
from scripts.merge_external_cir_train import select_fashion_gallery, verify_multi


def example(idx: int, refs: str = "AB", pos: str = "CD", neg: str = "EF") -> Row:
    return Row(idx, "cloth", "test", "match Product 1", tuple(refs), tuple(pos), tuple(neg))


class TestFashionGallery(unittest.TestCase):
    def test_keep_all_labels_before_round_robin_over_eligible_images(self) -> None:
        queries = [
            {"query_id": "a", "positive_ids": ["P"], "hard_negative_ids": ["N", "D"]},
            {"query_id": "b", "positive_ids": ["D"], "hard_negative_ids": []},
        ]
        gallery = list("PNDABC")
        rankings = {"a": ["X", "A", "C"], "b": ["B", "B", "C"]}
        self.assertEqual(select_fashion_gallery(queries, gallery, rankings, 3), list("DNP"))
        self.assertEqual(select_fashion_gallery(queries, gallery, rankings, 5), list("ABDNP"))
        self.assertEqual(select_fashion_gallery(queries, gallery, rankings, 6), sorted(gallery))

    def test_reject_incomplete_gallery_or_rankings(self) -> None:
        queries = [{"query_id": "q", "positive_ids": ["P"], "hard_negative_ids": ["N"]}]
        for gallery, rankings, size in [
            ("PA", {"q": ["A"]}, 2), ("PNA", {"q": ["A"]}, 1),
            ("PNA", {"q": ["A"]}, 4), ("PNA", {"q": ["P"]}, 3), ("PNA", {"other": ["A"]}, 3),
        ]:
            with self.subTest(gallery=gallery, rankings=rankings, size=size), self.assertRaises(ValueError):
                select_fashion_gallery(queries, list(gallery), rankings, size)


class TestMeritMulti(unittest.TestCase):
    def test_visual_comparison_excludes_labels_references_and_other_categories(self) -> None:
        gallery = list("ABCDEFGH")
        images = {i: {"category": "bag" if i != "H" else "shoe", "canonical_id": i} for i in gallery}
        queries = [{"gallery_positive_ids": ["A", "B"], "gallery_hard_negative_ids": ["C", "D", "H"],
                    "reference_ids": ["E"]}]
        # C beats F and G. D ties F and loses to G. H has no eligible peers.
        vectors = np.array([[1, 0], [0, 1], [0, 1], [0, -1], [1, 0], [-1, 0], [0.6, 0.8], [0, 1]])
        stats = compare(queries, gallery, images, vectors)
        self.assertEqual(stats["compared"], 2)
        self.assertEqual(stats["no_peers"], 1)
        self.assertEqual(stats["median_percentile"], 0.625)
        self.assertEqual(stats["top_decile"], 1)

    def test_selection_uses_all_roles_and_ordered_references(self) -> None:
        rows = [
            example(4, "AB", "DC", "FE"), example(1), example(2, "BA"),
            example(5, "GH"), example(6, "GH", "CE", "DF"),
            example(7, "IX"), example(8, "IJ", "CX"), example(9, "JK", "CD", "EX"),
            example(10, "KL"), example(11, "LM", "CC"), example(12, "MN", "CD", "EE"),
        ]
        chosen, audit = select(rows, {"X"}, {10})
        self.assertEqual([row.released_id for row in chosen], [1, 2])
        self.assertEqual(audit["duplicates_to_kept"], {4: 1})
        self.assertEqual(audit["conflicts"], [[5, 6]])
        self.assertEqual(audit["blocked"], [7, 8, 9, 10])
        self.assertEqual(audit["direct_holdout"], [10])

    def test_publication_and_merge_keep_query_local_labels(self) -> None:
        rows = [
            example(1), example(2, "GH", "EI", "CJ"), example(3, "KA", "CD", "EF"),
            example(4, "AL", "CM", "EF"), example(5, "AB", "CD", "EN"),
            example(6, "BA", "CF", "AEJX"),
        ]
        bundle = make_bundle(rows)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"CS419_EVAL_REGISTRY": str(Path(tmp) / "reg")}):
            root = Path(tmp)
            source = root / "merit_multi"
            cache = root / "cache"
            cache.mkdir()
            assets = {}
            for key in bundle["needed_ids"]:
                filename = f"{key}.jpg"
                (cache / filename).touch()
                assets[key] = {"filename": filename, "pixel_sha256": {"M": "C", "N": "D"}.get(key, key)}
            publish(source, "train", bundle, cache, assets, {"K", "X"}, {}, require_multiple=True)
            gallery = json.loads((source / "train_gallery.json").read_bytes())
            queries = json.loads((source / "train_queries.json").read_bytes())
            images = json.loads((source / "train_images.json").read_bytes())
            self.assertEqual(gallery, list("CDEFIJ"))
            self.assertEqual([q["released_query_id"] for q in queries], [1, 2, 6])
            self.assertEqual(queries[0]["gallery_hard_negative_ids"], ["E", "F"])
            self.assertEqual(queries[1]["gallery_positive_ids"], ["E", "I"])
            self.assertEqual(queries[2]["gallery_hard_negative_ids"], ["E", "J"])
            self.assertNotIn("K", images)
            self.assertNotIn("X", images)
            self.assertIn("A", images)
            write_json(source / "selection_plan.json", {"test": bundle})
            write_json(root / "merit/test_queries.json", [{"query_id": f"merit:test:{i}"} for i in range(20, 100)])
            write_json(root / "merit_shoes/val_queries.json", [{"query_id": f"merit:test:{i}"} for i in range(100, 130)])
            verify_multi(source, queries, gallery, images, set())
            with self.assertRaises(ValueError):
                verify_multi(source, queries, gallery, images, {"G"})
            with self.assertRaises(ValueError):
                verify_multi(source, queries, gallery + ["A"], images, set())
            queries[0]["caption"] = "unplanned"
            with self.assertRaises(ValueError):
                verify_multi(source, queries, gallery, images, set())
