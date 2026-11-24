"""Unit tests verifying CS419 compliance guardrails, metrics, pipeline & submission."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_demo_check import generate_demo_dataset
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import (
    DatasetSplitGuard,
    PinPointTrainingViolationError,
    QueryPrediction,
    RelevanceJudgment,
)
from src.evaluation.metrics import (
    average_precision_at_k,
    evaluate_predictions,
    recall_at_k,
)
from src.models.param_auditor import (
    ParameterBudgetExceededError,
    PipelineComplianceAuditor,
)
from src.models.reranker import AdaptiveRerankGate
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.submission.codabench_exporter import (
    SubmissionFormatError,
    export_codabench_submission,
    validate_predictions,
)


class TestCS419CIRSystem(unittest.TestCase):
    def test_pinpoint_training_strictly_blocked(self) -> None:
        with self.assertRaises(PinPointTrainingViolationError):
            DatasetSplitGuard.assert_trainable("PinPoint", "/data/pinpoint_private")
        with self.assertRaises(PinPointTrainingViolationError):
            PinPointEvalDataset("/tmp/fake", for_training=True)

    def test_4b_parameter_budget_enforced(self) -> None:
        auditor = PipelineComplianceAuditor(max_budget=4_000_000_000)
        auditor.register_component(
            role="Retriever",
            model_name="BAAI/bge-vl-large",
            license_name="MIT",
            declared_params=428_000_000,
        )
        auditor.register_component(
            role="Reranker",
            model_name="Qwen/Qwen3-VL-Reranker-2B",
            license_name="Apache-2.0",
            declared_params=2_128_000_000,
        )
        self.assertLessEqual(auditor.total_parameters, 4_000_000_000)

        # Adding another 2B model (total ~4.68B > 4.0B) MUST fail!
        with self.assertRaises(ParameterBudgetExceededError):
            auditor.register_component(
                role="IllegalExtraModel",
                model_name="Qwen/Qwen3-VL-Embedding-2B",
                license_name="Apache-2.0",
                declared_params=2_128_000_000,
            )

    def test_query_normalizer_paraphrase_and_negation(self) -> None:
        norm = QueryNormalizer()
        q1 = norm.normalize("Can you put black vertical stripes on this?")
        self.assertTrue(q1.is_question)
        self.assertIn("black vertical stripes", q1.canonical_text.lower())

        q2 = norm.normalize("Find me this dress without sleeves instead of long sleeves")
        self.assertTrue(q2.has_negation)
        self.assertTrue(q2.is_swap_or_remove)
        self.assertTrue(len(q2.removed_concepts) >= 1)

    def test_metrics_map_recall_and_hard_negatives(self) -> None:
        preds = [
            QueryPrediction(query_id="q_a", ranked_image_ids=["p1", "hn1", "p2", "x1"]),
            QueryPrediction(query_id="q_b", ranked_image_ids=["hn2", "p1", "p2", "x2"]),
        ]
        qrels = {
            "q_a": RelevanceJudgment(
                query_id="q_a",
                positive_ids={"p1", "p2"},
                hard_negative_ids={"hn1"},
                base_query_id="base1",
            ),
            "q_b": RelevanceJudgment(
                query_id="q_b",
                positive_ids={"p1", "p2"},
                hard_negative_ids={"hn2"},
                base_query_id="base1",
            ),
        }
        self.assertAlmostEqual(
            average_precision_at_k(["p1", "hn1", "p2"], {"p1", "p2"}, 10),
            (1.0 / 1.0 + 2.0 / 3.0) / 2.0,
            places=5,
        )
        self.assertAlmostEqual(recall_at_k(["p1", "x"], {"p1", "p2"}, 2), 0.5, places=5)
        res = evaluate_predictions(preds, qrels)
        self.assertGreater(res["mAP@10_no_hn"], res["mAP@10"])
        self.assertIn("NegRecall@10", res)
        self.assertIn("Ling_Sens", res)

    def test_adaptive_rerank_gate(self) -> None:
        gate = AdaptiveRerankGate(min_rerank_k=15, max_rerank_k=50, margin_threshold=0.06)
        confident_scores = np.array([0.92, 0.70, 0.68, 0.65, 0.60] + [0.40] * 45)
        dec_fast = gate.decide(confident_scores, is_multi_image=False, has_negation=False)
        self.assertEqual(dec_fast.rerank_k, 15)

        dec_multi = gate.decide(confident_scores, is_multi_image=True, has_negation=False)
        self.assertEqual(dec_multi.rerank_k, 50)

    def test_submission_validator_constraints(self) -> None:
        # K > 50 must fail
        bad_too_many = [QueryPrediction(query_id="q1", ranked_image_ids=[f"i{k}" for k in range(51)])]
        with self.assertRaises(SubmissionFormatError):
            validate_predictions(bad_too_many)

        # Duplicate IDs must fail
        bad_dup = [QueryPrediction(query_id="q1", ranked_image_ids=["i1", "i1", "i2"])]
        with self.assertRaises(SubmissionFormatError):
            validate_predictions(bad_dup)

    def test_end_to_end_pipeline_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            generate_demo_dataset(tmp_path / "bench")
            ds = PinPointEvalDataset(tmp_path / "bench", for_training=False)

            pipeline = AutonomousCIRPipeline(ROOT / "configs" / "default_4b_pipeline.yaml")
            pipeline.build_gallery_index(ds.corpus, save_dir=tmp_path / "idx")
            preds, diag = pipeline.retrieve_batch(ds.queries, top_k=10)

            self.assertEqual(len(preds), len(ds.queries))
            self.assertTrue(diag["compliance_audit"]["compliant"])

            metrics = evaluate_predictions(preds, ds.qrels)
            self.assertGreaterEqual(metrics["mAP@10"], 0.75)
            self.assertEqual(metrics["Ling_Sens"], 0.0)

            exported = export_codabench_submission(
                preds, tmp_path / "sub", expected_query_ids=[q.query_id for q in ds.queries]
            )
            self.assertTrue(Path(exported["zip"]).exists())


if __name__ == "__main__":
    unittest.main()
