from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.data.pseudo_labels import fit_thresholds, grouped_partitions, select_label
from src.data.schemas import CIRQuery
from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError


class TestPseudoLabelSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {"target_precision": 1.0, "min_calibration_positives": 2,
                       "min_calibration_negatives": 2, "min_accepted_per_class": 2}

    def test_thresholds_precision_and_tied_scores(self) -> None:
        result = fit_thresholds([(0.9, True), (0.8, True), (0.2, False), (0.1, False)], self.config)
        self.assertEqual(result["positive_threshold"], 0.8)
        self.assertEqual(result["negative_threshold"], 0.2)
        tied = fit_thresholds([(0.5, True), (0.5, True), (0.5, False), (0.5, False)], self.config)
        self.assertIsNone(tied["positive_threshold"])
        self.assertIsNone(tied["negative_threshold"])

    def test_insufficient_evidence_does_not_invent_labels(self) -> None:
        thresholds = fit_thresholds([(0.99, True)], self.config)
        self.assertEqual(select_label("unjudged", 0.999, thresholds, 0.25)["label"], "unknown")

    def test_annotations_and_ambiguity_survive_teacher_disagreement(self) -> None:
        thresholds = {"positive_threshold": 0.8, "negative_threshold": 0.2}
        self.assertEqual(select_label("positive", 0.01, thresholds, 0.25)["label"], "positive")
        self.assertEqual(select_label("negative", 0.99, thresholds, 0.25)["label"], "negative")
        self.assertEqual(select_label("ambiguous", 0.99, thresholds, 0.25)["label"], "unknown")
        selected = select_label("unjudged", 0.9, thresholds, 0.25)
        self.assertEqual((selected["label"], selected["weight"]), ("positive", 0.25))
        self.assertEqual(select_label("unjudged", 0.1, thresholds, 0.25)["label"], "negative")
        self.assertEqual(select_label("unjudged", 0.5, thresholds, 0.25)["weight"], 0.0)
        with self.assertRaises(ValueError):
            select_label("unjudged", float("nan"), thresholds, 0.25)

    def test_connected_images_never_cross_partitions(self) -> None:
        queries = [CIRQuery("a", ["1"], [], "", group_members=["1", "2"]),
                   CIRQuery("b", ["3"], [], "", group_members=["2", "3"]),
                   CIRQuery("c", ["4"], [], "", group_members=["3", "4"])]
        parts = grouped_partitions(queries, 42, 0.2, 0.2)
        self.assertEqual(len(set(parts.values())), 1)
        self.assertEqual(parts, grouped_partitions(list(reversed(queries)), 42, 0.2, 0.2))

    def test_packager_rejects_eval_data_and_escaping_paths(self) -> None:
        path = Path(__file__).resolve().parents[1] / "scripts/package_kaggle_components.py"
        spec = importlib.util.spec_from_file_location("pseudo_packager", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "CIRR"
            (root / "image_splits").mkdir(parents=True)
            (root / "image_splits/split.rc2.train.json").write_text(json.dumps({"id": "../outside.jpg"}))
            with patch.object(DatasetSplitGuard, "assert_no_eval_overlap"):
                with self.assertRaises(ValueError):
                    module.train_files(root)
            (root / DatasetSplitGuard.EVAL_ONLY_MARKER).write_text("eval only")
            with self.assertRaises(PinPointTrainingViolationError):
                module.train_files(root)

