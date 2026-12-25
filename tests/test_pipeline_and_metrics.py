"""Unit tests verifying CS419 compliance guardrails, metrics, pipeline & submission."""

from __future__ import annotations

import csv
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from zipfile import ZipFile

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
    CIRQuery,
    DatasetSplitGuard,
    EvalRegistryError,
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
    read_phase_query_ids,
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

    def test_image_components_group_transitive_overlap(self) -> None:
        from scripts.make_cirr_holdout import image_components

        groups = [["a", "b"], ["x", "y"], ["b", "c"], ["c", "d"]]
        queries = [
            CIRQuery(str(i), [group[0]], ["ref.png"], "change", group_members=group)
            for i, group in enumerate(groups)
        ]
        self.assertEqual(image_components(queries), [[0, 2, 3], [1]])

    def test_multi_reference_rrf_selects_new_candidates_with_cosine_scores(self) -> None:
        cfg = _local_only_config()
        cfg["retriever"]["dag_head"]["enabled"] = False
        cfg["retriever"]["multi_reference_rrf"] = {"enabled": True, "rank_constant": 60}
        pipeline = AutonomousCIRPipeline(cfg, load_reranker=False)
        ids = ["a", "b", "c", "ref"]
        pipeline.index.build(ids, ids, np.array([[1, 0], [0.8, 0.6], [0, 1], [0, 1]], dtype=np.float32))
        composed = np.array([1, 0], dtype=np.float32)
        per_ref = np.array([[0.6, 1], [0, 1]], dtype=np.float32)
        pooled, _ = pipeline.index.search(composed, top_k=2, exclude_ids={"ref"})
        self.assertEqual(pooled, ["a", "b"])

        candidates, scores = pipeline._multi_reference_pool(pooled, composed, per_ref, 2, {"ref"})
        self.assertEqual(candidates, ["b", "c"])
        np.testing.assert_allclose(scores, [0.8, 0.0])

    def test_export_preflight_checks_gallery_query_coverage_and_fallback(self) -> None:
        from scripts.check_retrieval_export import check_export
        from src.submission.config_trace import load_traced_config

        with tempfile.TemporaryDirectory() as tmp:
            output = export_codabench_submission([QueryPrediction(query_id="q", ranked_image_ids=["a"])], tmp)
            path = Path(output["zip"])
            diagnostics = {
                "run_config": load_traced_config(ROOT / "configs/shared_qwen_huy_phuc.yaml")[1],
                "model_mode": {"valid_for_submission": True, "fallback_mode": False},
                "compliance_audit": {
                    "compliant": True, "total_parameters": 42,
                    "components": [{"counted_mode": "exact_pytorch"}],
                },
            }
            self.assertEqual(check_export(path, diagnostics, ["q"], ["a"]), (1, 42))
            for trace in ({}, {**diagnostics["run_config"], "config_yaml": "changed: true"}):
                with self.assertRaisesRegex(SubmissionFormatError, "YAML"):
                    check_export(path, {**diagnostics, "run_config": trace}, ["q"], ["a"])
            with self.assertRaisesRegex(SubmissionFormatError, "outside the gallery"):
                check_export(path, diagnostics, ["q"], ["b"])
            with self.assertRaisesRegex(SubmissionFormatError, "Query ID mismatch"):
                check_export(path, diagnostics, ["q", "missing"], ["a"])
            diagnostics["model_mode"]["fallback_mode"] = True
            with self.assertRaisesRegex(SubmissionFormatError, "invalid for submission"):
                check_export(path, diagnostics, ["q"], ["a"])

    def test_codabench_export_uses_phase_ids_and_csv_lists(self) -> None:
        from scripts.check_retrieval_export import check_export
        from src.submission.config_trace import load_traced_config
        from scripts.run_retrieval import _submission_query_ids

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            queries = out / "queries.csv"
            queries.write_text("input_id,text\n00001,change\n00002,change\n", encoding="utf-8-sig")
            expected = read_phase_query_ids(queries)
            self.assertEqual(expected, ["00001", "00002"])
            self.assertEqual(_submission_query_ids(queries, ["00002", "00001"]), expected)
            with self.assertRaisesRegex(SystemExit, "Phase input IDs do not match"):
                _submission_query_ids(queries, ["1", "2"])

            ranked = ["00092", "ảnh,có dấu"]
            predictions = [QueryPrediction("00001", ranked), QueryPrediction("00002", [])]
            exported = export_codabench_submission(predictions, out, expected_query_ids=expected)
            path = Path(exported["zip"])
            with ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), ["submission.csv"])
                content = archive.read("submission.csv").decode("utf-8")
                self.assertEqual(content.splitlines()[0], "input_id,image_ids")
                rows = list(csv.DictReader(StringIO(content)))
                self.assertEqual([row["input_id"] for row in rows], expected)
                self.assertEqual([json.loads(row["image_ids"]) for row in rows], [ranked, []])
            diagnostics = {
                "run_config": load_traced_config(ROOT / "configs/shared_qwen_huy_phuc.yaml")[1],
                "model_mode": {"valid_for_submission": True, "fallback_mode": False},
                "compliance_audit": {
                    "compliant": True, "total_parameters": 42,
                    "components": [{"counted_mode": "exact_pytorch"}],
                },
            }
            self.assertEqual(check_export(path, diagnostics, expected, ranked), (2, 42))
            with ZipFile(path, "w") as archive:
                archive.writestr("submission.csv", "input_id,image_ids\n00001,[]\n00001,[]\n")
            with self.assertRaisesRegex(SubmissionFormatError, "Duplicate query_id"):
                check_export(path, diagnostics, expected, ranked)
            with ZipFile(path, "w") as archive:
                archive.writestr("results.json", "{}")
            with self.assertRaisesRegex(SubmissionFormatError, "only submission.csv"):
                check_export(path, diagnostics, expected, ranked)

    def test_phase_mapping_preserves_ranking_and_requires_matching_queries(self) -> None:
        from scripts.run_retrieval import _finalize, _submission_query_ids
        from scripts.check_retrieval_export import check_export
        from src.submission.codabench_exporter import phase_predictions
        from src.submission.config_trace import load_traced_config

        empty, = phase_predictions([QueryPrediction("12", [])], "cirr")
        self.assertEqual((empty.query_id, empty.ranked_image_ids), ("cirr:val:q:12", []))
        for dataset, raw, phase in (("cirr", "12", "cirr:val:q:12"), ("pinpoint", "query_00012", "pinpoint:q:00012")):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                queries = out / "queries.csv"
                queries.write_text(f"input_id\n{phase}\n", encoding="utf-8")
                expected = _submission_query_ids(queries, [raw], dataset)
                if dataset == "cirr":
                    with self.assertRaises(SystemExit):
                        _submission_query_ids(queries, [raw], dataset, "test1")
                trace = load_traced_config(CONFIG_PATH)[1]
                diag = {
                    "run_config": dict(**trace, dataset_type=dataset, submission_queries=str(queries)),
                    "model_mode": {"valid_for_submission": True, "fallback_mode": False},
                    "compliance_audit": dict(compliant=True, total_parameters=42,
                                             components=[{"counted_mode": "exact_pytorch"}]),
                }
                pred = QueryPrediction(raw, ["b", "a"])
                path = _finalize([pred], diag, expected, {}, out, None)
                self.assertEqual(pred.ranked_image_ids, ["b", "a"])
                ranked = [f"{dataset}:img:b", f"{dataset}:img:a"]
                self.assertEqual(json.loads((out / "results.json").read_bytes()), {phase: ranked})
                for gallery in (ranked, ["a", "b"]):
                    self.assertEqual(check_export(path, diag, expected, gallery), (1, 42))
                with self.assertRaisesRegex(SubmissionFormatError, "outside the gallery"):
                    check_export(path, diag, expected, ["a", "c"])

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

    def test_cs419_overall_score_counts_missing_empty_and_repeated_results(self) -> None:
        qrels = {
            qid: RelevanceJudgment(query_id=qid, positive_ids={"a", "b"})
            for qid in ("ranked", "omitted", "empty")
        }
        predictions = [QueryPrediction("ranked", ["a", "a", "b"]), QueryPrediction("empty", [])]
        metrics = evaluate_predictions(predictions, qrels)
        self.assertEqual(metrics["num_evaluated_queries"], 3)
        self.assertAlmostEqual(metrics["mAP@1"], 1 / 3, places=5)
        self.assertAlmostEqual(metrics["Recall@1"], 1 / 6, places=5)
        self.assertAlmostEqual(metrics["mAP@5"], (1 + 2 / 3) / 6, places=5)
        self.assertAlmostEqual(metrics["Recall@5"], 1 / 3, places=5)
        weighted_ap = 0.30 / 3 + 0.70 * (1 + 2 / 3) / 6
        weighted_recall = 0.30 / 6 + 0.70 / 3
        self.assertAlmostEqual(
            metrics["Overall_Score"], 2 * weighted_ap * weighted_recall / (weighted_ap + weighted_recall),
            places=5,
        )
        self.assertEqual(evaluate_predictions([], qrels)["Overall_Score"], 0.0)
        precise = evaluate_predictions(predictions, qrels, precision=6)
        self.assertEqual(precise["mAP@1"], 0.333333)
        self.assertEqual(precise["Recall@1"], 0.166667)
        self.assertEqual(precise["Overall_Score"], round(2 * weighted_ap * weighted_recall / (weighted_ap + weighted_recall), 6))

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

        # Scored lists must be in descending order (FR-03)
        from src.data.schemas import RetrievalCandidate

        def scored(values: list[float]) -> QueryPrediction:
            cands = [RetrievalCandidate(f"i{n}", v, v) for n, v in enumerate(values)]
            return QueryPrediction("q1", [c.image_id for c in cands], candidates=cands)

        validate_predictions([scored([0.9, 0.5, 0.5, 0.1])])
        with self.assertRaises(SubmissionFormatError):
            validate_predictions([scored([0.5, 0.9])])
        with self.assertRaises(SubmissionFormatError):
            validate_predictions([scored([float("nan"), 0.1])])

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

    def test_p0_stage1_config_is_valid_in_strict_mode(self) -> None:
        """The shipped P0 baseline (head off, reranker off) must pass strict mode and
        audit only the model that runs, even though a checkpoint path is configured."""
        from unittest import mock

        from src.models.backbones import LightweightLocalVisualTextBackbone

        class _RealLikeBackbone(LightweightLocalVisualTextBackbone):
            is_fallback = False  # stands in for loaded BGE-VL weights

        cfg = yaml.safe_load(
            (ROOT / "configs" / "p0_stage1_only.yaml").read_text(encoding="utf-8")
        )
        self.assertFalse(cfg["retriever"]["dag_head"]["enabled"])
        self.assertFalse(cfg["reranker"]["enabled"])
        cfg["retriever"]["dag_head"]["checkpoint_path"] = "does/not/exist.pt"
        with mock.patch(
            "src.pipeline.cir_pipeline.build_backbone",
            return_value=_RealLikeBackbone(),
        ):
            pipeline = AutonomousCIRPipeline(cfg, allow_local_fallback=False)
        self.assertEqual(pipeline.fallback_components, [])
        self.assertIsNone(pipeline.reranker)
        roles = [c["role"] for c in pipeline.auditor.to_dict()["components"]]
        self.assertEqual(roles, ["Stage-1 Multimodal Backbone"])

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

    def test_pinpoint_guard_blocks_one_prefixed_image_in_a_large_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            DatasetSplitGuard.register_eval_only(tmp, ["AbC123"])
        corpus = [f"fashioniq:B{i}" for i in range(20_000)]
        DatasetSplitGuard.assert_no_eval_overlap("FashionIQ", corpus)
        for leaked in ("abc123", "fashioniq:abc123", "images/abc123.jpg", "C:\\data\\fashioniq:abc123.webp"):
            with self.subTest(leaked), self.assertRaises(PinPointTrainingViolationError):
                DatasetSplitGuard.assert_no_eval_overlap("FashionIQ", [*corpus, leaked])

    def test_pinpoint_guard_stops_on_a_damaged_registry(self) -> None:
        registry = DatasetSplitGuard.registry_path()
        for damaged in ('["0123456789abcdef", "01', '{"0123456789abcdef": 1}', "[1, 2]", ""):
            registry.write_text(damaged, encoding="utf-8")
            with self.subTest(damaged), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(EvalRegistryError):
                    DatasetSplitGuard.assert_no_eval_overlap("CIRR/train", ["a"])
                with self.assertRaises(EvalRegistryError):
                    DatasetSplitGuard.register_eval_only(tmp, ["b"])
            self.assertEqual(registry.read_text(encoding="utf-8"), damaged)

    def test_pinpoint_guard_warns_until_pinpoint_is_registered(self) -> None:
        with self.assertWarnsRegex(RuntimeWarning, "holds 0 image IDs"):
            DatasetSplitGuard.assert_no_eval_overlap("CIRR/train", ["a"])
        with tempfile.TemporaryDirectory() as tmp:
            DatasetSplitGuard.register_eval_only(tmp, [f"pin{i}" for i in range(DatasetSplitGuard.MIN_REGISTRY_SIZE)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            DatasetSplitGuard.assert_no_eval_overlap("CIRR/train", ["a"])
        self.assertEqual([p.name for p in DatasetSplitGuard.registry_path().parent.iterdir()], ["registry.json"])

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

    # ---- Query normalizer keeps the edit verb, strips only the wrapper --------
    def test_query_normalizer_keeps_modification_verbs(self) -> None:
        norm = QueryNormalizer()
        cases = {
            "Can you make it red?": "Make it red",
            "Could you change the color to red?": "Change the color to red",
            "Can you put black vertical stripes on this?": "Put black vertical stripes",
            "I want the dress to be black": "Dress to be black",
            "Add black vertical stripes": "Add black vertical stripes",
        }
        for raw, expected in cases.items():
            self.assertEqual(norm.normalize(raw).canonical_text, expected, raw)

    def test_query_normalizer_removed_concepts_word_boundary(self) -> None:
        norm = QueryNormalizer()
        # "piano keys" must not be read as "no keys".
        self.assertEqual(norm.normalize("show piano keys in white").removed_concepts, [])
        q = norm.normalize("Find me this dress without sleeves instead of long sleeves")
        self.assertEqual(q.removed_concepts, ["sleeves", "long sleeves"])

    # ---- mAP@K denominator stays configurable (requirements §11 Q3) ---------
    def test_ap_denominator_options(self) -> None:
        ranked = ["p1", "x", "p2"]
        positives = {"p1", "p2", "p3", "p4"}
        # Precisions at hits: 1/1 and 2/3, K = 3.
        self.assertAlmostEqual(
            average_precision_at_k(ranked, positives, 3), (1.0 + 2.0 / 3.0) / 3.0, places=6
        )
        self.assertAlmostEqual(
            average_precision_at_k(ranked, positives, 3, denominator="positives"),
            (1.0 + 2.0 / 3.0) / 4.0,
            places=6,
        )
        with self.assertRaises(ValueError):
            average_precision_at_k(ranked, positives, 3, denominator="bogus")

    # ---- PinPoint diagnostics follow the official utils/metrics.py ----------
    def test_neg_recall_uses_min_negatives_k_denominator(self) -> None:
        from src.evaluation.metrics import neg_recall_at_k

        negatives = {f"n{i}" for i in range(15)}
        ranked = ["n0", "p1", "n1", "x", "n2", "x2", "x3", "x4", "x5", "x6", "n3"]
        # 3 negatives in the top-10, divided by min(15, 10) = 10.
        self.assertAlmostEqual(neg_recall_at_k(ranked, negatives, 10), 0.3, places=6)
        self.assertAlmostEqual(neg_recall_at_k(["n0"], {"n0", "n1"}, 10), 0.5, places=6)
        self.assertEqual(neg_recall_at_k(["a"], set(), 10), 0.0)

    def test_delta_map_pct_is_relative_to_map_with_negatives(self) -> None:
        preds = [QueryPrediction(query_id="q", ranked_image_ids=["n0", "p1", "p2"])]
        qrels = {
            "q": RelevanceJudgment(query_id="q", positive_ids={"p1", "p2"}, hard_negative_ids={"n0"})
        }
        res = evaluate_predictions(preds, qrels)
        ap_all = (1.0 / 2.0 + 2.0 / 3.0) / 2.0  # 0.58333
        self.assertAlmostEqual(res["mAP@10"], round(ap_all, 5), places=5)
        self.assertAlmostEqual(res["mAP@10_no_hn"], 1.0, places=5)
        self.assertAlmostEqual(res["Delta_mAP_pct"], round(100.0 * (1.0 - ap_all) / ap_all, 3), places=3)
        self.assertAlmostEqual(res["NegRecall@10"], 1.0, places=5)

    # ---- Official PinPoint release (parquet + index_signatures.txt) ---------
    @unittest.skipUnless(
        __import__("importlib").util.find_spec("pyarrow"), "requires pyarrow"
    )
    def test_pinpoint_official_parquet_loader(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "eval_release"
            root.mkdir()
            (root / "index_signatures.txt").write_text("aa11\nbb22\ncc33\ndd44\n", encoding="utf-8")
            table = pa.table(
                {
                    "query_id": ["00001", "00001", "00002"],
                    "query_image_signature": ["aa11", "aa11", "aa11"],
                    "query_image_signature2": [None, None, "bb22"],
                    "instruction": ["make it red", "can you make it red?", "combine them"],
                    "positive_candidates": [["cc33"], ["cc33"], ["dd44"]],
                    "negative_candidates": [["dd44"], ["dd44"], []],
                }
            )
            pq.write_table(table, root / "pinpoint_licensed.parquet")
            ds = PinPointEvalDataset(root)
            self.assertEqual(len(ds.corpus), 4)
            self.assertEqual([q.query_id for q in ds.queries], ["00001", "00001_p1", "00002"])
            self.assertEqual(ds.queries[2].reference_ids, ["aa11", "bb22"])
            self.assertTrue(ds.queries[2].is_multi_image)
            # Paraphrases group by reference pair, like the official evaluate.py.
            self.assertEqual(ds.qrels["00001"].base_query_id, ds.qrels["00001_p1"].base_query_id)
            self.assertEqual(ds.qrels["00001"].hard_negative_ids, {"dd44"})
            self.assertTrue((root / DatasetSplitGuard.EVAL_ONLY_MARKER).exists())
            # Query references and labels are fingerprinted too, not only the index.
            registry = set(json.loads(DatasetSplitGuard.registry_path().read_text(encoding="utf-8")))
            self.assertIn(DatasetSplitGuard._fingerprint("aa11"), registry)
            (root / "index_signatures.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                PinPointEvalDataset(root)

    def test_neg_recall_averages_over_all_queries(self) -> None:
        preds = [
            QueryPrediction(query_id="q1", ranked_image_ids=["n0", "p1"]),
            QueryPrediction(query_id="q2", ranked_image_ids=["p2", "x"]),
        ]
        qrels = {
            "q1": RelevanceJudgment(query_id="q1", positive_ids={"p1"}, hard_negative_ids={"n0"}),
            "q2": RelevanceJudgment(query_id="q2", positive_ids={"p2"}),
        }
        res = evaluate_predictions(preds, qrels)
        # q1: 1/min(1, 10) = 1.0; q2 has no negatives and counts as 0.0 (official).
        self.assertAlmostEqual(res["NegRecall@10"], 0.5, places=6)
        # mAP@10 = (0.5 + 1.0) / 2 = 0.75; no-hn = 1.0 -> +33.333%.
        self.assertAlmostEqual(res["Delta_mAP_pct"], 33.333, places=3)

    # ---- CIRR official protocol: target_hard only ---------------------------
    def test_cirr_official_positives_are_target_hard_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "captions").mkdir()
            (root / "image_splits").mkdir()
            ids = ["ref", "tgt", "soft", "neg1", "neg2", "neg3"]
            (root / "image_splits" / "split.rc2.val.json").write_text(
                json.dumps({i: f"./dev/{i}.png" for i in ids}), encoding="utf-8"
            )
            caption = {
                "pairid": 7,
                "reference": "ref",
                "caption": "make it red",
                "target_hard": "tgt",
                "target_soft": {"tgt": 1.0, "soft": 0.5, "neg1": -1.0},
                "img_set": {"id": 1, "members": ids},
            }
            (root / "captions" / "cap.rc2.val.json").write_text(
                json.dumps([caption]), encoding="utf-8"
            )
            ds = CIRRDataset(root, split="val")
            rel = ds.qrels["7"]
            self.assertEqual(rel.positive_ids, {"tgt"})
            # Plausible (0.5) targets are neither positives nor hard negatives.
            self.assertEqual(rel.hard_negative_ids, {"neg1", "neg2", "neg3"})
            self.assertEqual(ds.target_hard["7"], "tgt")

    # ---- Index lookups are O(1) and consistent ------------------------------
    def test_index_embedding_lookup_by_id(self) -> None:
        from src.indexing.faiss_index import OfflineVectorIndex

        vecs = np.eye(4, dtype=np.float32)
        idx = OfflineVectorIndex(embed_dim=4, prefer_faiss=False)
        idx.build(["a", "b", "c", "d"], ["pa", "pb", "pc", "pd"], vecs)
        np.testing.assert_allclose(idx.get_embedding_by_id("c"), vecs[2])
        self.assertIsNone(idx.get_embedding_by_id("missing"))
        np.testing.assert_allclose(idx.get_embeddings_by_ids(["d", "a"]), vecs[[3, 0]])
        with tempfile.TemporaryDirectory() as tmp:
            idx.save(tmp)
            loaded = OfflineVectorIndex.load(tmp, prefer_faiss=False)
            np.testing.assert_allclose(loaded.get_embedding_by_id("b"), vecs[1])

    # ---- DAG head disabled = backbone-native composed query (ablation) ------
    def test_dag_disabled_returns_native_composed_mean(self) -> None:
        from src.models.dag_cir_head import DAGCIRCombiner

        comb = DAGCIRCombiner(embed_dim=4, enabled=False)
        refs = np.eye(4, dtype=np.float32)[:2]
        text = np.array([0, 0, 1, 0], dtype=np.float32)
        native = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.float32)
        q, attn = comb.compose_single(refs, text, native_composed_vecs=native)
        expected = native / np.linalg.norm(native, axis=1, keepdims=True)
        expected = expected.mean(axis=0)
        np.testing.assert_allclose(q, expected / np.linalg.norm(expected), atol=1e-6)
        np.testing.assert_allclose(attn, [0.5, 0.5])

    def test_dag_enabled_pools_native_vectors_per_reference(self) -> None:
        from src.models.dag_cir_head import DAGCIRCombiner

        comb = DAGCIRCombiner(embed_dim=8, native_blend_weight=1.0)
        rng = np.random.default_rng(0)
        refs, text = rng.standard_normal((3, 8)), rng.standard_normal(8)
        native = rng.standard_normal((3, 8)).astype(np.float32)
        q, attn = comb.compose_single(refs, text, native_composed_vecs=native)
        unit = native / np.linalg.norm(native, axis=1, keepdims=True)
        pooled = attn @ unit
        # With weight 1.0 the query is exactly the attention-pooled native vector.
        np.testing.assert_allclose(q, pooled / np.linalg.norm(pooled), atol=1e-5)
        self.assertAlmostEqual(float(attn.sum()), 1.0, places=5)

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("torch"), "requires torch"
    )
    def test_dag_checkpoint_without_matching_backbone_is_rejected(self) -> None:
        import torch

        from src.models.dag_cir_head import DAGCIRCombiner, build_pytorch_dag_head

        head = build_pytorch_dag_head(embed_dim=8, hidden_dim=16)
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "legacy.pt"
            torch.save({"model_state_dict": head.state_dict()}, legacy)
            good = Path(tmp) / "good.pt"
            torch.save(
                {"model_state_dict": head.state_dict(), "backbone_model": "BB",
                 "embed_dim": 8, "hidden_dim": 16},
                good,
            )
            for path, expect_loaded in ((legacy, False), (good, True)):
                comb = DAGCIRCombiner(
                    embed_dim=8, hidden_dim=16, checkpoint_path=str(path),
                    device="cpu", expected_backbone="BB",
                )
                self.assertEqual(comb.has_trained_weights, expect_loaded, path.name)

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("torch")
        and __import__("importlib").util.find_spec("safetensors"),
        "requires torch + safetensors",
    )
    def test_backbone_weight_repairs(self) -> None:
        """Re-randomized tensors are restored from the file; position_ids rebuilt."""
        import torch
        from safetensors.torch import save_file

        from src.models.backbones import _rebuild_position_ids, _restore_checkpoint_weights

        class Emb(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.position_embedding = torch.nn.Embedding(5, 3)
                self.register_buffer("position_ids", torch.zeros(1, 5, dtype=torch.long), persistent=False)

        model = torch.nn.Sequential(Emb(), torch.nn.Linear(3, 2))
        with tempfile.TemporaryDirectory() as tmp:
            save_file({k: v.clone() for k, v in model.state_dict().items()}, f"{tmp}/model.safetensors")
            original = model[1].weight.detach().clone()
            with torch.no_grad():
                model[1].weight.normal_()  # what the legacy _init_weights does
            self.assertEqual(_restore_checkpoint_weights(model, tmp), 1)
            self.assertTrue(torch.equal(model[1].weight, original))
            self.assertEqual(_restore_checkpoint_weights(model, tmp), 0)
        self.assertEqual(_rebuild_position_ids(model), 1)
        self.assertEqual(model[0].position_ids.tolist(), [[0, 1, 2, 3, 4]])

    # ---- Reranker prompt follows the official Qwen3-VL-Reranker layout -------
    def test_reranker_prompt_layout(self) -> None:
        from src.models.reranker import QWEN3_VL_RERANKER_SYSTEM_PROMPT, CrossModalReranker

        rr = CrossModalReranker(model_name="lightweight_local_reranker", instruction="INSTR")
        msgs = rr.build_messages(["r1.png", "r2.png"], "make it red", "cand.png")
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"][0]["text"], QWEN3_VL_RERANKER_SYSTEM_PROMPT)
        content = msgs[1]["content"]
        kinds = [c["type"] for c in content]
        self.assertEqual(kinds, ["text", "text", "image", "image", "text", "text", "image"])
        self.assertEqual(content[0]["text"], "<Instruct>: INSTR")
        self.assertEqual(content[1]["text"], "<Query>:")
        self.assertEqual(content[4]["text"], "make it red")
        self.assertEqual(content[5]["text"], "\n<Document>:")
        self.assertEqual(content[6]["image"], "cand.png")


class TestTwoPhaseExecution(unittest.TestCase):
    """`--phase stage1/rerank/fuse` must reproduce the one-pass ranking exactly."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._old_registry = os.environ.get(DatasetSplitGuard.REGISTRY_ENV_VAR)
        os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = str(self.tmp / "registry.json")
        self.bench = generate_demo_dataset(self.tmp / "bench")
        self.cfg = _local_only_config()
        # Small gate pool so the fast path (min_rerank_k) and the tail are both exercised.
        self.cfg["reranker"]["adaptive_gate"].update(
            {"stage1_pool_size": 12, "min_rerank_k": 4, "max_rerank_k": 8, "margin_threshold": 0.0, "entropy_threshold": 99.0}
        )
        self.cfg["retriever"]["dag_head"]["checkpoint_path"] = None
        self.cfg_path = self._write_cfg(self.cfg, "cfg.yaml")

    def tearDown(self) -> None:
        if self._old_registry is None:
            os.environ.pop(DatasetSplitGuard.REGISTRY_ENV_VAR, None)
        else:
            os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = self._old_registry
        self._tmp.cleanup()

    def _write_cfg(self, cfg: dict, name: str) -> Path:
        path = self.tmp / name
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path

    def _run(
        self,
        phase: str,
        out: str,
        cfg_path: Path | None = None,
        *extra: str,
        strict: bool = False,
        dataset_type: str = "cirr",
    ) -> Path:
        from scripts.run_retrieval import main

        # The demo benchmark is in the unified corpus.json/queries.json layout, which
        # CIRRDataset reads too (--score-full-pool is refused on PinPoint).
        argv = [
            "--phase", phase, "--config", str(cfg_path or self.cfg_path),
            "--dataset-type", dataset_type, "--split", "val", "--data-dir", str(self.bench),
            "--output-dir", str(self.tmp / out), "--work-dir", str(self.tmp / "work"),
            "--top-k", "10", *extra,
        ]
        if not strict:
            argv.append("--allow-fallback")
        return main(argv)

    def _diag(self, out: str) -> dict:
        return json.loads((self.tmp / out / "pipeline_diagnostics.json").read_text(encoding="utf-8"))

    def test_fallback_scores_never_become_valid(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")  # debug run: fallback reranker scores are cached
        # A strict rerank refuses a work dir that already holds fallback scores ...
        with self.assertRaisesRegex(FallbackModelError, "holds reranker scores"):
            self._run("rerank", "two", strict=True)
        # ... a strict fuse refuses to export them ...
        with self.assertRaises(FallbackModelError):
            self._run("fuse", "two", strict=True)
        # ... and a debug fuse flags them.
        zip_path = self._run("fuse", "two")
        self.assertTrue(zip_path.name.endswith(".FALLBACK_DO_NOT_SUBMIT.zip"))
        self.assertFalse(self._diag("two")["model_mode"]["valid_for_submission"])

    def test_scores_of_another_stage1_run_are_never_reused(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")
        changed = yaml.safe_load(yaml.safe_dump(self.cfg))
        changed["query_normalizer"]["strip_conversational_prefix"] = False
        changed_path = self._write_cfg(changed, "changed.yaml")
        self._run("stage1", "two", changed_path)  # canonical texts change -> new run id
        with self.assertRaises(SystemExit):  # old scores are ignored, not silently reused
            self._run("fuse", "two", changed_path)
        self._run("rerank", "two", changed_path)
        self._run("fuse", "two", changed_path)
        self._run("all", "one_pass", changed_path)
        self.assertEqual(self._results("one_pass"), self._results("two"))

    def test_edited_score_file_is_rejected(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")
        scores = next((self.tmp / "work").glob("rerank_scores.*.jsonl"))
        rows = [json.loads(line) for line in scores.read_text(encoding="utf-8").splitlines()]
        first = next(iter(rows[0]["scores"]))
        rows[0]["scores"][first] = 0.999
        scores.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self._run("fuse", "two")
        # Resuming must not re-hash the edit into validity.
        with self.assertRaisesRegex(SystemExit, "modified after --phase rerank"):
            self._run("rerank", "two")
        with self.assertRaises(SystemExit):
            self._run("fuse", "two")

    def test_preplaced_score_file_is_rejected(self) -> None:
        self._run("stage1", "two")
        run_id = json.loads((self.tmp / "work" / "stage1_meta.json").read_text(encoding="utf-8"))["stage1_run_id"]
        fake = {"query_id": "q1_imperative", "scores": {"img_red_plain": 1.0}, "rerank_ms": 1.0,
                "stage1_run": run_id, "fallback": False}
        (self.tmp / "work" / "rerank_scores.shard0-of-1.jsonl").write_text(json.dumps(fake) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "no --phase rerank"):
            self._run("rerank", "two")

    def test_interrupted_tail_is_dropped_and_rescored(self) -> None:
        self._run("all", "one_pass")
        self._run("stage1", "two")
        self._run("rerank", "two")
        scores = self.tmp / "work" / "rerank_scores.shard0-of-1.jsonl"
        lines = scores.read_text(encoding="utf-8").splitlines(keepends=True)
        # Simulate a crash: the last query was written but the meta never recorded it,
        # and its line is corrupted (half-written).
        meta_path = self.tmp / "work" / "rerank_meta.shard0-of-1.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        kept = "".join(lines[:-1]).encode("utf-8")
        import hashlib

        meta["scores_bytes"] = len(kept)
        meta["scores_sha256"] = hashlib.sha256(kept).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        scores.write_bytes(kept + lines[-1].encode("utf-8")[: len(lines[-1]) // 2])
        with self.assertRaises(SystemExit):
            self._run("fuse", "two")  # unverified tail present
        self._run("rerank", "two")    # truncates the tail, rescores that query
        self._run("fuse", "two")
        self.assertEqual(self._results("one_pass"), self._results("two"))

    def test_score_file_without_meta_is_rejected(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")
        work = self.tmp / "work"
        genuine = next(work.glob("rerank_scores.*.jsonl")).read_text(encoding="utf-8").splitlines()
        row = json.loads(genuine[0])
        row["scores"] = {cid: 1.0 - p for cid, p in row["scores"].items()}  # hand-made override
        row["fallback"] = False
        (work / "rerank_scores.zz_manual.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "without a matching rerank_meta"):
            self._run("fuse", "two")

    def test_pinpoint_labels_do_not_drive_tuning(self) -> None:
        self._run("stage1", "pp", dataset_type="pinpoint")
        with self.assertRaises(SystemExit):
            self._run("rerank", "pp", None, "--score-full-pool", dataset_type="pinpoint")
        self._run("rerank", "pp", dataset_type="pinpoint")
        self._run("fuse", "pp", dataset_type="pinpoint")
        self.assertNotIn("evaluation_metrics", self._diag("pp"))
        self.assertFalse(self._diag("pp")["pinpoint_labels_scored"])
        with self.assertRaisesRegex(SystemExit, "allow-fallback"):
            self._run("fuse", "pp", None, "--final-pinpoint-eval", dataset_type="pinpoint")
        self.assertNotIn("evaluation_metrics", self._diag("pp"))
        # A PinPoint export always covers every query, and its cache is never swept.
        with self.assertRaisesRegex(SystemExit, "every query"):
            self._run("fuse", "pp", None, "--shard", "0/2", dataset_type="pinpoint")
        with self.assertRaisesRegex(SystemExit, "CIRR labels only"):
            self._sweep()

    def test_pinpoint_evaluation_records_each_method_without_a_lock(self) -> None:
        from argparse import Namespace
        from scripts.run_retrieval import _eval_qrels, _final_eval_metadata

        args = Namespace(final_pinpoint_eval=True, config="cfg.yaml", top_k=10, allow_fallback=False)
        first = _final_eval_metadata(args, "pinpoint", self.cfg)
        args.top_k = 20
        second = _final_eval_metadata(args, "pinpoint", self.cfg)
        self.assertNotEqual(first["method_fingerprint"], second["method_fingerprint"])
        ds = Namespace(qrels={"q": {"id": 1}})
        self.assertEqual(_eval_qrels(args, "pinpoint", ds), ds.qrels)
        args.final_pinpoint_eval = False
        self.assertIsNone(_final_eval_metadata(args, "pinpoint", self.cfg))
        self.assertEqual(_eval_qrels(args, "pinpoint", ds), {})

    def test_checkpoint_content_is_fingerprinted(self) -> None:
        from src.pipeline.stages import stage1_fingerprint

        ckpt = self.tmp / "head.pt"
        ckpt.write_bytes(b"weights v1")
        cfg = yaml.safe_load(yaml.safe_dump(self.cfg))
        cfg["retriever"]["dag_head"].update({"enabled": True, "checkpoint_path": str(ckpt)})
        first = stage1_fingerprint(cfg)
        ckpt.write_bytes(b"weights v2")  # retrained into the same path
        self.assertNotEqual(first, stage1_fingerprint(cfg))
        cfg["retriever"]["dag_head"]["enabled"] = False  # head unused: contents irrelevant
        off = stage1_fingerprint(cfg)
        ckpt.write_bytes(b"weights v3")
        self.assertEqual(off, stage1_fingerprint(cfg))

    def test_eval_only_folder_is_never_read_as_cirr(self) -> None:
        # A CIRR-typed cache built on a folder that is later registered as evaluation-only
        # (e.g. PinPoint loaded through the CIRR loader) can no longer drive tuning or scoring.
        self._run("stage1", "two")
        self._run("rerank", "two", None, "--score-full-pool")
        # Fusing a cirr-typed cache as PinPoint would score PinPoint labels through it.
        with self.assertRaisesRegex(SystemExit, "differs from the stage-1 run"):
            self._run("fuse", "x", dataset_type="pinpoint")
        PinPointEvalDataset(self.bench, for_training=False)  # registers the folder as eval-only
        with self.assertRaises(PinPointTrainingViolationError):
            self._sweep()
        with self.assertRaises(PinPointTrainingViolationError):
            self._run("fuse", "two", None, "--shard", "0/2")
        with self.assertRaises(PinPointTrainingViolationError):
            self._run("stage1", "again")

    def test_fuse_on_a_query_subset(self) -> None:
        self._run("all", "one_pass")
        self._run("stage1", "two")
        self._run("rerank", "two", None, "--shard", "0/2", "--score-full-pool")
        with self.assertRaises(SystemExit):  # half the queries have no scores
            self._run("fuse", "two")
        zip_path = self._run("fuse", "sub", None, "--shard", "0/2")

        order = [
            json.loads(line)["query_id"]
            for line in (self.tmp / "work" / "stage1.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        kept = order[0::2]
        full, sub = self._results("one_pass"), self._results("sub")
        self.assertEqual(list(sub), kept)
        self.assertEqual(sub, {q: full[q] for q in kept})  # same ranking as one-pass
        diag = self._diag("sub")
        self.assertEqual(diag["query_subset"], {"shard": "0/2", "num_queries": len(kept), "of_queries": len(order)})
        self.assertFalse(diag["model_mode"]["valid_for_submission"])
        self.assertTrue(zip_path.name.endswith("_DO_NOT_SUBMIT.zip"))

    def test_query_manifest_is_applied_before_shards_and_export_is_flagged(self) -> None:
        self._run("stage1", "two")
        order = [
            json.loads(line)["query_id"]
            for line in (self.tmp / "work" / "stage1.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        wanted = [order[1], order[3]]
        path = self.tmp / "grouped_holdout.json"
        path.write_text(json.dumps(wanted[::-1]), encoding="utf-8")
        options = ("--query-ids", str(path), "--shard", "0/2")
        self._run("rerank", "two", None, *options, "--score-full-pool")
        zip_path = self._run("fuse", "sub", None, *options)
        self.assertEqual(list(self._results("sub")), wanted[:1])
        self.assertIn("query_ids_sha256", self._diag("sub")["query_subset"])
        self.assertFalse(self._diag("sub")["model_mode"]["valid_for_submission"])
        self.assertTrue(zip_path.name.endswith("_DO_NOT_SUBMIT.zip"))

    def test_rrf_uses_fallback_embeddings_on_normal_stage1_path(self) -> None:
        self.cfg["retriever"]["multi_reference_rrf"] = {"enabled": True, "rank_constant": 60}
        path = self._write_cfg(self.cfg, "rrf.yaml")
        self._run("stage1", "two", path)
        records = [
            json.loads(line)
            for line in (self.tmp / "work" / "stage1.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        multi = next(record for record in records if record["is_multi_image"])
        ids = multi["candidate_ids"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & set(multi["reference_ids"]))
        self.assertEqual(sorted(multi["stage1_scores"], reverse=True), multi["stage1_scores"])

    def test_subset_export_is_flagged(self) -> None:
        from scripts.run_retrieval import _finalize

        preds = [QueryPrediction(query_id="q", ranked_image_ids=["a"])]
        out = self.tmp / "flag"
        zip_path = _finalize(preds, {}, ["q"], {}, out, "SUBSET")
        self.assertEqual(zip_path.name, "codabench_submission.SUBSET_DO_NOT_SUBMIT.zip")
        self.assertFalse((out / "codabench_submission.zip").exists())
        # A later valid export does not leave the stale flagged zip beside it.
        self.assertEqual(_finalize(preds, {}, ["q"], {}, out, None).name, "codabench_submission.zip")
        self.assertEqual(list(out.glob("*DO_NOT_SUBMIT*")), [])

    def _sweep(self, *extra: str) -> dict:
        from scripts.sweep_fusion import main as sweep_main

        return sweep_main([
            "--config", str(self.cfg_path), "--data-dir", str(self.bench), "--split", "val",
            "--output-dir", str(self.tmp / "two"), "--work-dir", str(self.tmp / "work"),
            "--bootstrap", "50", "--allow-fallback", *extra,
        ])

    def test_sweep_replays_fuse_exactly(self) -> None:
        import csv

        self._run("stage1", "two")
        self._run("rerank", "two")
        with self.assertRaisesRegex(SystemExit, "score-full-pool"):
            self._sweep()  # gate-selected scores only: other gates cannot be replayed
        self._run("rerank", "two", None, "--score-full-pool")
        grid = ("--alphas", "0.2,0.68", "--tail-priors", "0.35", "--margins", "0.0,inf",
                "--entropies", "99.0", "--min-ks", "4")
        summary = self._sweep(*grid)
        self.assertEqual(summary["grid_size"], 4)  # the config's own values are in this grid

        # The config row is what --phase fuse exports with the config ...
        self._run("fuse", "two")
        fused = self._diag("two")["evaluation_metrics"]
        # ... and any other row is what it exports with that row's values.
        tuned = yaml.safe_load(yaml.safe_dump(self.cfg))
        tuned["fusion"]["rerank_weight_alpha"] = 0.2
        tuned["reranker"]["adaptive_gate"]["margin_threshold"] = float("inf")
        self._run("fuse", "tuned", self._write_cfg(tuned, "tuned.yaml"))
        fused_tuned = self._diag("tuned")["evaluation_metrics"]
        with (self.tmp / "two" / "sweep" / "fusion_sweep.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        row_tuned = next(r for r in rows if float(r["alpha"]) == 0.2 and r["margin"] == "inf")
        for metric in ("Recall@1", "Recall@5", "mAP@10", "mAP@50"):
            self.assertAlmostEqual(summary["config_row"][metric], fused[metric], places=5)
            self.assertAlmostEqual(float(row_tuned[metric]), fused_tuned[metric], places=5)
        self.assertEqual(len(summary["two_fold"]), 2)
        # --limit keeps the first N queries (the scored part of an unfinished rerank run).
        self.assertEqual(self._sweep(*grid, "--limit", "2")["num_queries"], 2)

    def _results(self, out: str) -> dict:
        return json.loads((self.tmp / out / "results.json").read_text(encoding="utf-8"))

    def _scored_lines(self) -> int:
        return sum(
            len(p.read_text(encoding="utf-8").splitlines())
            for p in (self.tmp / "work").glob("rerank_scores.*.jsonl")
        )

    def test_two_phase_matches_one_pass_and_resumes(self) -> None:
        zip_all = self._run("all", "one_pass")
        self._run("stage1", "two")
        self._run("rerank", "two")
        lines_after_first = self._scored_lines()
        self._run("rerank", "two", self._write_cfg(self.cfg, "resume.yaml"))  # no new scores
        self.assertEqual(self._scored_lines(), lines_after_first)
        zip_two = self._run("fuse", "two")

        self.assertEqual(self._results("one_pass"), self._results("two"))
        # Fallback runs stay flagged in both modes.
        self.assertTrue(zip_all.name.endswith(".FALLBACK_DO_NOT_SUBMIT.zip"))
        self.assertTrue(zip_two.name.endswith(".FALLBACK_DO_NOT_SUBMIT.zip"))
        diag = json.loads((self.tmp / "two" / "pipeline_diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["execution_mode"], "two_phase")
        self.assertFalse(diag["model_mode"]["valid_for_submission"])
        self.assertTrue(diag["compliance_audit"]["compliant"])

        # Every export records which config file and split produced it (CR-06).
        import hashlib

        cfg_sha = hashlib.sha256(self.cfg_path.read_bytes()).hexdigest()
        for d in (self._diag("one_pass"), diag):
            self.assertEqual(d["run_config"]["config_path"], str(self.cfg_path))
            self.assertEqual(d["run_config"]["config_sha256"], cfg_sha)
            self.assertEqual(d["run_config"]["config_yaml"].encode(), self.cfg_path.read_bytes())
            self.assertEqual(d["run_config"]["split"], "val")
            self.assertEqual(d["run_config"]["top_k"], 10)
            self.assertTrue(d["run_config"]["allow_fallback"])
            self.assertIn("git_commit", d["run_config"])
        self.assertEqual(diag["stage1_run_config"]["config_sha256"], cfg_sha)
        self.assertEqual([m["config_sha256"] for m in diag["rerank_run_configs"]], [cfg_sha])
        self.assertEqual(diag["rerank_run_configs"][0]["config_path"], str(self.cfg_path))

    def test_rerank_trace_keeps_each_yaml_that_contributed_scores(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")
        other = self._write_cfg(self.cfg, "full.yaml")
        self._run("rerank", "two", other, "--score-full-pool")
        self._run("fuse", "two")
        self.assertEqual([m["config_path"] for m in self._diag("two")["rerank_run_configs"]],
                         [str(self.cfg_path), str(other)])

    def test_sharded_rerank_matches_one_pass(self) -> None:
        self._run("all", "one_pass")
        self._run("stage1", "two")
        self._run("rerank", "two", None, "--shard", "0/2")
        self._run("rerank", "two", None, "--shard", "1/2")
        self._run("fuse", "two")
        self.assertEqual(self._results("one_pass"), self._results("two"))

    def test_fuse_guards_and_offline_tuning(self) -> None:
        self._run("stage1", "two")
        self._run("rerank", "two")

        # Different reranker config -> cached scores are refused.
        other = yaml.safe_load(yaml.safe_dump(self.cfg))
        other["reranker"]["instruction"] = "a different instruction"
        with self.assertRaises(SystemExit):
            self._run("fuse", "x", self._write_cfg(other, "other.yaml"))

        # Fusion weights are tunable offline without rescoring.
        tuned = yaml.safe_load(yaml.safe_dump(self.cfg))
        tuned["fusion"]["rerank_weight_alpha"] = 0.2
        self._run("fuse", "tuned", self._write_cfg(tuned, "tuned.yaml"))

        # A gate that needs more scores than cached fails loudly ...
        deeper = yaml.safe_load(yaml.safe_dump(self.cfg))
        deeper["reranker"]["adaptive_gate"]["min_rerank_k"] = 8
        deeper_path = self._write_cfg(deeper, "deeper.yaml")
        with self.assertRaises(SystemExit):
            self._run("fuse", "deeper", deeper_path)
        # ... unless the full pool was scored once.
        self._run("rerank", "two", None, "--score-full-pool")
        self._run("fuse", "deeper", deeper_path)

        # Changing a retriever setting invalidates the stage-1 cache.
        retr = yaml.safe_load(yaml.safe_dump(self.cfg))
        retr["retriever"]["dag_head"]["ortho_repulsion_beta"] = 0.5
        with self.assertRaises(SystemExit):
            self._run("fuse", "y", self._write_cfg(retr, "retr.yaml"))


class TestKaggleRunner(unittest.TestCase):
    """Multi-GPU orchestration helpers (the GPU steps themselves run on Kaggle)."""

    def test_sub_shards_cover_exactly_the_shard(self) -> None:
        from scripts.kaggle_run import sub_shards

        n_queries = 4181
        for shard_i, shard_n, k in [(0, 1, 2), (0, 14, 2), (7, 14, 2), (3, 5, 3)]:
            subs = [tuple(int(v) for v in s.split("/")) for s in sub_shards(shard_i, shard_n, k)]
            picked = sorted(q for a, b in subs for q in range(n_queries) if q % b == a)
            self.assertEqual(picked, [q for q in range(n_queries) if q % shard_n == shard_i])

    def test_bf16_config_refused_on_old_gpus(self) -> None:
        from scripts.kaggle_run import _check_precision

        t4 = [{"name": "Tesla T4", "capability": [7, 5]}]
        bf16 = {"retriever": {"dtype": "bfloat16"}, "reranker": {"dtype": "bfloat16"}}
        fp16 = {"retriever": {"dtype": "float16"}, "reranker": {"dtype": "float16"}}
        with self.assertRaisesRegex(SystemExit, "float16 config"):
            _check_precision(bf16, t4)
        _check_precision(fp16, t4)
        _check_precision(bf16, [{"name": "A100", "capability": [8, 0]}])

    def test_bge_launcher_handles_sibling_images_on_kaggle(self) -> None:
        from unittest.mock import patch
        from scripts.kaggle_package import LAUNCH

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code" / "scripts"
            code.mkdir(parents=True)
            (code / "run_retrieval.py").touch()
            for folder in ("cirr/captions", "cirr/image_splits", "dev", "test1"):
                (root / "CIRR" / folder).mkdir(parents=True)
            for split, images in (("val", "dev"), ("test1", "test1")):
                job = dict(name="smoke", split=split, config="config.yaml", dataset_type="cirr",
                           top_k=50, shard="0/1", score_full_pool=False)
                paths = {"/kaggle/input": root, "/kaggle/working": root / "work"}
                namespace = {"job": job}
                # Check the Linux launcher without requiring symlink privileges on Windows.
                with patch("pathlib.Path", side_effect=lambda path: paths.get(path, Path(path))), \
                     patch.object(Path, "symlink_to", autospec=True) as link, patch("subprocess.run") as run:
                    exec(LAUNCH, namespace)
                    overlay = namespace["overlay"]
                    self.addCleanup(overlay.cleanup)
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("--data-dir") + 1], overlay.name)
                    self.assertEqual([call.args[1] for call in link.call_args_list],
                                     [root / "CIRR" / name for name in ("cirr/captions", "cirr/image_splits", images)])

    def test_package_bundles_code_without_data(self) -> None:
        from scripts.kaggle_package import main as package

        with tempfile.TemporaryDirectory() as tmp:
            out = package([
                "--username", "someone", "--name", "job1", "--config", "configs/p1_rerank_gate_margin.yaml",
                "--shard", "0/14", "--score-full-pool", "--out", tmp,
            ])
            self.assertTrue((out / "code" / "scripts" / "run_retrieval.py").is_file())
            self.assertTrue((out / "code" / "configs" / "p1_rerank_gate_margin.yaml").is_file())
            self.assertFalse(any(p.name == "__pycache__" for p in (out / "code").rglob("*")))
            meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
            launcher = out / "kernel" / meta["code_file"]
            compile(launcher.read_text(encoding="utf-8"), launcher.name, "exec")
            self.assertTrue(meta["is_private"])
            self.assertIn("someone/cs419-cir-code", meta["dataset_sources"])
            job = json.loads((out / "kernel" / "job.json").read_text(encoding="utf-8"))
            self.assertTrue((out / "code" / job["config"]).is_file())
            self.assertEqual((job["shard"], job["score_full_pool"]), ("0/14", True))
        # The output folder is wiped first: never outputs/ itself or anything outside it.
        for bad in ("outputs", "docs"):
            with self.assertRaisesRegex(SystemExit, "strictly inside outputs"):
                package(["--username", "u", "--name", "j", "--config", "configs/p1_rerank_gate_margin.yaml", "--out", bad])


if __name__ == "__main__":
    unittest.main()
