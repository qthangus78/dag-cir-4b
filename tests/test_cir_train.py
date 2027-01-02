from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.data.cir_train import load_corpus, load_queries, load_teacher, undisputed
from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError

ROOT = Path(__file__).resolve().parents[1]


class ReaderTests(unittest.TestCase):
    @patch.object(DatasetSplitGuard, "MIN_REGISTRY_SIZE", 1)
    def test_corpus_rejects_evaluation_images_with_or_without_prefix(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train, evaluation = root / "train", root / "evaluation"
            train.mkdir()
            evaluation.mkdir()
            with patch.dict(os.environ, {DatasetSplitGuard.REGISTRY_ENV_VAR: str(root / "registry.json")}):
                DatasetSplitGuard.register_eval_only(evaluation, ["heldout"])
                for image_id in ("heldout", "source:heldout", "allowed"):
                    with self.subTest(image_id=image_id):
                        rows = [{"image_id": image_id, "image_path": "photo.jpg"}]
                        (train / "corpus_train.json").write_text(json.dumps(rows), encoding="utf-8")
                        if image_id == "allowed":
                            self.assertEqual(load_corpus(train), {image_id: train / "photo.jpg"})
                        else:
                            with self.assertRaises(PinPointTrainingViolationError):
                                load_corpus(train)

    def test_excluded_and_repeated_queries_are_refused(self) -> None:
        good = dict(query_id="q", train_eligible=True, reference_ids=["r"], positive_ids=["t"])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "teacher_8b.jsonl").write_text(json.dumps(dict(query_id="q", scores={})) + "\n", encoding="utf-8")
            for rows, valid in (([good], True), ([good, good], False), ([good | {"train_eligible": False}], False)):
                (path / "queries_train.json").write_text(json.dumps(rows), encoding="utf-8")
                if valid:
                    self.assertEqual(load_queries(path), rows)
                else:
                    with self.assertRaises(ValueError):
                        load_queries(path)
            self.assertEqual(list(load_teacher(path)), ["q"])

    def test_labels_that_the_8b_contradicts_can_be_left_out(self) -> None:
        row = undisputed(dict(positive_ids=["t", "judge"], hard_negative_ids=["n", "odd"], disputed_ids=["judge", "odd"]))
        self.assertEqual((row["positive_ids"], row["hard_negative_ids"]), (["t"], ["n"]))

    def test_pack_builders_read_no_other_label_file(self) -> None:
        """The V11 pack missed the reviewed labels because it read several label files."""
        for name in ("build_v11_pack.py", "build_wemm_lora.py"):
            text = (ROOT / "kaggle" / name).read_text(encoding="utf-8")
            self.assertIn("from src.data.cir_train import", text)
            for other in ("train_embed", "review_labels", "top8_labels", "top6_labels", "teacher_top20"):
                self.assertNotIn(other, text, name)

    @unittest.skipUnless((ROOT / "data/cir/train/teacher_8b.jsonl").is_file(), "needs the local train set")
    def test_every_query_judged_by_the_32b_has_an_8b_list(self) -> None:
        """V10 to V12 and the first two query LoRAs never saw these CIRR queries, because their 8B lists were not merged."""
        scored = load_teacher().keys()
        judged = [q for q in load_queries() if q.get("qwen32b_positive") or q.get("qwen32b_negative_ids") or q["reviewed_positive_ids"]]
        self.assertGreater(len(judged), 3000)
        self.assertEqual([q["query_id"] for q in judged if q["query_id"] not in scored], [])

    @unittest.skipUnless((ROOT / "data/cir/train/teacher_8b.jsonl").is_file(), "needs the local train set")
    def test_every_scored_query_has_an_s1_list(self) -> None:
        """The pack builder skips a query without an S1 list, which hid 162 FashionIQ queries that the 8B had scored."""
        self.assertEqual([i for i, r in load_teacher().items() if not r["s1_ids"]], [])

    @unittest.skipUnless((ROOT / "data/cir/train/queries_train.json").is_file(), "needs the local train set")
    def test_oacirr_keeps_only_source_negatives(self) -> None:
        """ADR 0031 keeps the original identity negatives after removing the extra review."""
        oacirr = [q for q in load_queries() if q["source"] == "OACIRR Fashion"]
        self.assertEqual(len(oacirr), 220)
        self.assertEqual(sum(len(q["positive_ids"]) for q in oacirr), 228)
        for q in oacirr:
            with self.subTest(query_id=q["query_id"]):
                self.assertEqual(q["reviewed_negative_ids"], [])
                self.assertEqual(len(set(q["source_hard_negative_ids"])), 9)
                self.assertCountEqual(q["hard_negative_ids"], q["source_hard_negative_ids"])


if __name__ == "__main__":
    unittest.main()
