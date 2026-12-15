
"""Regression checks for the frozen CIRR mining shortlist."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import build_cir_s1_mining_notebooks as builder
from cir_s1_mining import RERANKER_MODEL, RERANKER_REVISION, audit_model, score_pool
from check_cir_s1_mining import verify_zip


class S1ShortlistTest(unittest.TestCase):
    def test_archive_normalizes_windows_lines_and_checks_provenance(self) -> None:
        content = b'{"source":"cirr","split":"train"}\n'
        expected = sha256(content).hexdigest()
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cohort.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(builder.COHORT_PREFIX + "queries.jsonl", content.replace(b"\n", b"\r\n"))
                archive.writestr(builder.COHORT_PREFIX + "manifest.json", '{"cirr_train_id":"source"}')
            with patch.object(builder, "frozen_ids", return_value=["1"]) as validate:
                with self.assertRaisesRegex(ValueError, "Archived cohort"):
                    builder.load_cohort(path, None, "source")
                with patch.object(builder, "COHORT_SHA256", expected):
                    with self.assertRaisesRegex(ValueError, "Archived cohort"):
                        builder.load_cohort(path, None, "different")
                    validate.assert_not_called()
                    self.assertEqual(builder.load_cohort(path, None, "source"), (["1"], expected))
                    validate.assert_called_once()

    def setUp(self) -> None:
        self.pool = [{"image_id": f"img-{rank}", "s1_rank": rank, "s1_score": 1 / rank}
                     for rank in range(1, 21)]

    def test_uses_reranker_top6_then_best_remaining_in_original_top10(self) -> None:
        leading = [3, 17, 1, 12, 4, 18]
        scores = [0.1] * 20
        for position, rank in enumerate(leading):
            scores[rank - 1] = 1 - position * 0.1
        ranked, selected = score_pool(self.pool, scores)
        self.assertEqual([row["s1_rank"] for row in selected], leading + [2, 5])
        self.assertEqual([row["rerank_rank"] for row in selected], list(range(1, 9)))
        self.assertEqual([row["selection_branch"] for row in selected], ["reranker"] * 6 + ["s1_top10"] * 2)
        self.assertEqual([row["selection_slot"] for row in selected], list(range(1, 9)))
        self.assertEqual(len(ranked), 20)
        self.assertNotIn("rerank_rank", self.pool[0])

    def test_s1_extras_can_be_far_below_the_reranker_top8(self) -> None:
        scores = [rank / 20 for rank in range(1, 21)]
        _, selected = score_pool(self.pool, scores)
        self.assertEqual([row["s1_rank"] for row in selected], [20, 19, 18, 17, 16, 15, 1, 2])
        self.assertEqual([row["rerank_rank"] for row in selected[-2:]], [20, 19])

    def test_ties_use_s1_rank_and_bad_scores_are_rejected(self) -> None:
        _, selected = score_pool(self.pool, [0.5] * 20)
        self.assertEqual([row["s1_rank"] for row in selected], list(range(1, 9)))
        with self.assertRaises(ValueError):
            score_pool(self.pool, [0.5] * 19 + [float("nan")])
        with self.assertRaises(ValueError):
            score_pool(self.pool[:-1] + [self.pool[0]], [0.5] * 20)

    def test_offline_reranker_retains_failed_budget_verdict(self) -> None:
        report = audit_model("offline_mining_reranker", RERANKER_MODEL, "Apache-2.0", 8_000_000_000, None)
        self.assertFalse(report["compliant"])
        self.assertEqual(report["total_parameters"], 8_000_000_000)

    def test_review_zip_rejects_scores_from_previous_2b_model(self) -> None:
        s1 = {"depth": 20}
        manifest = {
            "s1": s1,
            "valid_for_submission": False,
            "train_eligible": False,
            "reranker_revision": RERANKER_REVISION,
            "reranker_audit": {"components": [
                {"model_name": "Qwen/Qwen3-VL-Reranker-2B", "counted_mode": "exact_pytorch"},
            ]},
        }
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "pinned reranker"):
                verify_zip(path, s1)
