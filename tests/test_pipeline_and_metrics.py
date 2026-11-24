"""Unit tests verifying CS419 compliance guardrails, metrics, pipeline & submission."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from scripts.run_demo_check import generate_demo_dataset
from src.data.cirr_dataset import CIRRDataset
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
from src.pipeline.cir_pipeline import AutonomousCIRPipeline, FallbackModelError
from src.submission.codabench_exporter import (
    SubmissionFormatError,
    export_codabench_submission,
    validate_predictions,
)


CONFIG_PATH = ROOT / "configs" / "default_4b_pipeline.yaml"


def _local_only_config() -> dict:
    """Production config forced onto stand-in models, independent of installed weights."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["retriever"]["backbone_name"] = "lightweight_local"
    cfg["reranker"]["model_name"] = "lightweight_local_reranker"
    return cfg


class TestCS419CIRSystem(unittest.TestCase):
    def setUp(self) -> None:
        # Keep the eval-only registry out of the repo during tests.
        self._tmp = tempfile.TemporaryDirectory()
        self._old_registry = os.environ.get(DatasetSplitGuard.REGISTRY_ENV_VAR)
        os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = str(
            Path(self._tmp.name) / "registry.json"
        )

    def tearDown(self) -> None:
        if self._old_registry is None:
            os.environ.pop(DatasetSplitGuard.REGISTRY_ENV_VAR, None)
        else:
            os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = self._old_registry
        self._tmp.cleanup()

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

            pipeline = AutonomousCIRPipeline(_local_only_config())
            pipeline.build_gallery_index(ds.corpus, save_dir=tmp_path / "idx")
            preds, diag = pipeline.retrieve_batch(ds.queries, top_k=10)

            self.assertEqual(len(preds), len(ds.queries))
            self.assertTrue(diag["compliance_audit"]["compliant"])
            # Stand-in models must be visible in diagnostics, never silent.
            self.assertTrue(diag["model_mode"]["fallback_mode"])
            self.assertFalse(diag["model_mode"]["valid_for_submission"])

            metrics = evaluate_predictions(preds, ds.qrels)
            self.assertGreaterEqual(metrics["mAP@10"], 0.75)
            self.assertEqual(metrics["Ling_Sens"], 0.0)

            exported = export_codabench_submission(
                preds, tmp_path / "sub", expected_query_ids=[q.query_id for q in ds.queries]
            )
            self.assertTrue(Path(exported["zip"]).exists())


    # ---- Fallback models must never be silent (REQ CR-06) -------------------
    def test_strict_mode_rejects_fallback_models(self) -> None:
        with self.assertRaises(FallbackModelError):
            AutonomousCIRPipeline(_local_only_config(), allow_local_fallback=False)

    def test_audit_names_the_model_that_actually_runs(self) -> None:
        pipeline = AutonomousCIRPipeline(_local_only_config())
        names = [c["model_name"] for c in pipeline.auditor.to_dict()["components"]]
        self.assertTrue(any("FALLBACK" in n for n in names), names)

    def test_index_built_with_other_backbone_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            generate_demo_dataset(tmp_path / "bench")
            ds = PinPointEvalDataset(tmp_path / "bench")
            pipeline = AutonomousCIRPipeline(_local_only_config())
            pipeline.build_gallery_index(ds.corpus, save_dir=tmp_path / "idx")

            meta_path = tmp_path / "idx" / "index_metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["indexing_stats"]["backbone_model"] = "BAAI/bge-vl-large"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(FallbackModelError):
                pipeline.load_gallery_index(tmp_path / "idx")

    # ---- PinPoint guard must survive renaming / repackaging (REQ DR-02) ------
    def test_pinpoint_guard_survives_folder_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = generate_demo_dataset(tmp_path / "pinpoint_private")
            PinPointEvalDataset(bench)  # registers the folder as eval-only
            renamed = bench.rename(tmp_path / "my_cirr_extra")
            with self.assertRaises(PinPointTrainingViolationError):
                DatasetSplitGuard.assert_trainable("CIRR", renamed)
            # A parent folder that contains it is blocked too.
            with self.assertRaises(PinPointTrainingViolationError):
                DatasetSplitGuard.assert_trainable("CIRR", tmp_path)

    def test_pinpoint_guard_detects_copied_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = generate_demo_dataset(tmp_path / "eval_set")
            ds = PinPointEvalDataset(bench)
            # Simulate re-packaging the same images without the marker file.
            (bench / DatasetSplitGuard.EVAL_ONLY_MARKER).unlink(missing_ok=True)
            leaked = [item.image_id for item in ds.corpus]
            with self.assertRaises(PinPointTrainingViolationError):
                DatasetSplitGuard.assert_no_eval_overlap("CIRR/train", leaked)
            # Unrelated IDs pass.
            DatasetSplitGuard.assert_no_eval_overlap(
                "CIRR/train", [f"train-{i}-0-img0" for i in range(200)]
            )

    def test_cirr_training_loader_runs_overlap_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench = generate_demo_dataset(tmp_path / "eval_set")
            PinPointEvalDataset(bench)
            # Copy the eval corpus/queries into a fresh, unmarked "CIRR" folder.
            fake_cirr = tmp_path / "cirr_copy"
            fake_cirr.mkdir()
            for name in ("corpus.json", "queries.json"):
                (fake_cirr / name).write_text(
                    (bench / name).read_text(encoding="utf-8"), encoding="utf-8"
                )
            with self.assertRaises(PinPointTrainingViolationError):
                CIRRDataset(fake_cirr, split="train", for_training=True)


if __name__ == "__main__":
    unittest.main()
