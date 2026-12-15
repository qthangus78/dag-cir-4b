from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError
from src.training.losses import compute_hard_negative_cir_loss


class TestAugmentedCIRRTrain(unittest.TestCase):
    def test_unified_references_outside_gallery_keep_order_and_are_guarded(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "train_manifest"
            root.mkdir()
            images = Path(tmp) / "source_images"
            images.mkdir()
            for name in ("candidate.jpg", "ref_a.jpg", "ref_b.jpg"):
                (images / name).touch()
            corpus = [{"image_id": "target", "image_path": "../source_images/candidate.jpg"}]
            queries = [{
                "query_id": "merit:train:1", "modification_text": "Combine both images",
                "reference_ids": ["merit:ref_b", "merit:ref_a"],
                "reference_paths": ["../source_images/ref_b.jpg", "../source_images/ref_a.jpg"],
                "positive_ids": ["target"],
            }]
            (root / "corpus_train.json").write_text(json.dumps(corpus), encoding="utf-8")
            (root / "queries_train.json").write_text(json.dumps(queries), encoding="utf-8")

            data = CIRRDataset(root, split="train", for_training=True)
            self.assertEqual([row.image_id for row in data.corpus], ["target"])
            self.assertEqual(data.queries[0].reference_paths, [
                str((images / "ref_b.jpg").resolve()), str((images / "ref_a.jpg").resolve()),
            ])
            (images / DatasetSplitGuard.EVAL_ONLY_MARKER).touch()
            with self.assertRaises(PinPointTrainingViolationError):
                CIRRDataset(root, split="train", for_training=True)

    @unittest.skipUnless(find_spec("torch"), "PyTorch required for loss test")
    def test_annotated_alternate_positive_is_masked_from_batch_negatives(self) -> None:
        import torch

        vectors = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        targets = torch.tensor([11, 12])
        positives = torch.tensor([[11, 12], [12, -1]])
        _, stats = compute_hard_negative_cir_loss(
            vectors, vectors, vectors, target_ids=targets, known_positive_ids=positives,
        )
        self.assertAlmostEqual(stats["loss_infonce"], 0.34657359)
