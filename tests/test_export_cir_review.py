from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts.export_cir_review import cirr_candidates, distill_row, extend_gallery, make_labels, write_kit
from src.data.cirr_dataset import CIRRDataset


class TestCIRReview(unittest.TestCase):
    def setUp(self) -> None:
        self.query = {
            "source": "CIRR", "query_id": "a", "reference_ids": ["r"], "positive_ids": ["p"],
            "modification_text": "Change color", "hard_negative_ids": ["x", "n"],
        }
        self.gallery = {"r", "p", "x", "n", "soft"}
        self.proposals = [{"candidate_id": "x", "visual_label": "positive", "proposed_label": "uncertain"}]

    def test_official_anchor_and_qwen_override_member_negatives(self) -> None:
        official = {
            "target_hard": "p", "reference": "r", "caption": "Change color",
            "img_set": {"members": list(self.gallery)}, "target_soft": {"soft": 0.5},
        }
        proposals = self.proposals + [{"candidate_id": "p", "visual_label": "negative"},
                                      {"candidate_id": "outside_set", "visual_label": "hard_negative"}]
        labels = make_labels(self.query, proposals, self.gallery, official)
        self.assertEqual(labels["multiple_positive"], ["p", "x"])
        self.assertEqual(labels["target_negative_overridden"], ["p"])
        self.assertEqual(labels["hard_negative"], ["n", "soft"])
        self.assertFalse(labels["train_eligible"])
        self.assertFalse(labels["valid_for_submission"])

    def test_all_visual_positives_and_no_fashion_negatives(self) -> None:
        proposals = self.proposals + [
            {"candidate_id": "n", "visual_label": "positive", "manual_review": True},
            {"candidate_id": "p", "visual_label": "positive"},
            {"candidate_id": "r", "visual_label": "positive"},
            {"candidate_id": "soft", "visual_label": "hard_negative"},
        ]
        for source in ("FashionIQ", "M-FashionIQ"):
            labels = make_labels(dict(self.query, source=source), proposals, self.gallery)
            self.assertEqual(labels["hard_negative"], [])
            self.assertEqual(labels["multiple_positive"], ["n", "p", "r", "x"])
            self.assertEqual(labels["teacher_additions"], ["n", "r", "x"])

    def test_restore_missing_gallery_id_or_stop(self) -> None:
        current = [{"image_id": "p"}]
        previous = [{"image_id": "n"}, {"image_id": "x"}]
        grouped = {"a": self.proposals}
        self.assertEqual(extend_gallery(current, grouped, previous), current + [previous[1]])
        self.assertEqual(len(current), 1)
        with self.assertRaises(ValueError):
            extend_gallery(current, grouped, [])

    def test_cirr_recovers_original_duplicate_id_and_only_fills_missing_verdicts(self) -> None:
        row = {"candidate_id": "p", "judgment_history": [{"label": "positive"}, {"label": "negative"}],
               "query_id": "a", "modification": "edit", "reference_ids": ["r"],
               "duplicates": [{"id": "x", "judgment_history": [], "pair_id": "dup"}]}
        backup = {"candidate_id": "x", "query_id": "a", "modification": "edit", "reference_id": "r",
                  "visual_label": "positive", "response_valid": True}
        reviews = list(cirr_candidates(row, {"dup": backup}))
        self.assertEqual([r["visual_label"] for r in reviews], ["negative", "positive"])
        self.assertEqual(reviews[1]["candidate_id"], "x")
        with self.assertRaises(ValueError):
            list(cirr_candidates(row, {"dup": dict(backup, candidate_id="p")}))

    def test_merit_multi_targets_and_released_negatives(self) -> None:
        q = dict(self.query, source="MERIT", positive_ids=["p", "soft"], hard_negative_ids=["r", "n"])
        labels = make_labels(q, self.proposals, self.gallery)
        self.assertEqual(labels["multiple_positive"], ["p", "soft", "x"])
        self.assertEqual(labels["hard_negative"], ["n"])
        reviews = [{"candidate_id": "n", "visual_label": "positive", "proposed_label": "hard_negative"}]
        labels = make_labels(q, reviews, self.gallery)
        self.assertEqual(labels["multiple_positive"], ["n", "p", "soft"])
        self.assertEqual(labels["hard_negative"], [])
        self.assertEqual(q["hard_negative_ids"], ["r", "n"])

    def test_distillation_loader_sees_only_accepted_labels(self) -> None:
        q = dict(self.query, source="FashionIQ")
        proposals = self.proposals + [{"candidate_id": "n", "visual_label": "positive", "manual_review": True}]
        review = make_labels(q, proposals, self.gallery)
        train = distill_row(q, review)
        self.assertTrue(train["train_eligible"])
        self.assertFalse(review["train_eligible"])
        self.assertFalse(train["valid_for_submission"])
        self.assertEqual(q["positive_ids"], ["p"])
        self.assertNotIn("pending_review", train)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = [{"image_id": i, "image_path": i + ".jpg"} for i in self.gallery]
            (root / "corpus_train.json").write_text(json.dumps(corpus), encoding="utf-8")
            (root / "queries_train.json").write_text(json.dumps([train]), encoding="utf-8")
            with patch.dict(os.environ, {"CS419_EVAL_REGISTRY": str(root / "eval.json")}):
                ds = CIRRDataset(root, split="train", for_training=True)
            self.assertEqual(ds.qrels["a"].positive_ids, {"p", "x", "n"})
            self.assertEqual(ds.qrels["a"].hard_negative_ids, set())

    def test_rewrite_preserves_order_and_omits_labels(self) -> None:
        text = "Match <Product 1> <image>\nA </Product 1> and <Product 2> <image> B </Product 2>"
        q = dict(self.query, source_manifest="merit", category="chair", reference_ids=["b", "a"],
                 modification_text=text)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "queries.zip"
            write_kit([q], path)
            with ZipFile(path) as archive:
                row = json.loads(archive.read("merit.jsonl"))
            self.assertEqual(row["text_to_rewrite"], "Match [REF1] and [REF2]")
            self.assertEqual(row["reference_ids"], ["b", "a"])
            self.assertNotIn("positive_ids", row)
            with self.assertRaises(ValueError):
                write_kit([dict(q, modification_text=text.replace("Product 2", "Product 3"))], path)
