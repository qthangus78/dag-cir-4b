from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import yaml

from src.data.handoff import Condition, ConditionSet
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.condition_replay import (
    HOLISTIC, Variant, compare, default_variants, paired_bootstrap, replay, variant_probs,
)
from src.models.condition_verifier import AggregationConfig, ConditionVerifier
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.pipeline.condition_splitter import (
    CLAUSE_SPLITTER_ID, SPLITTER_ID, split_clauses, split_conditions, splitter_for,
)
from src.pipeline.stages import Stage1Record

CONFIG = ROOT / "configs/shared_qwen_per_condition.yaml"


def kinds(result: ConditionSet) -> list[tuple[str, str]]:
    return [("neg" if c.negated else "ref" if c.reference_id else "global", c.text) for c in result.conditions]


class ClauseSplitterTest(unittest.TestCase):
    def test_splits_edit_clauses_and_classifies_them(self) -> None:
        result = split_clauses("q", "Remove the audience and add a house in the background.", ["r"])
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.splitter_config_id, CLAUSE_SPLITTER_ID)
        self.assertEqual(kinds(result), [("neg", "The image contains the audience."),
                                         ("ref", "Add a house in the background.")])
        self.assertEqual(result.conditions[1].reference_id, "r")

    def test_descriptive_clauses_are_global(self) -> None:
        result = split_clauses("q", "The dog is on a rock and there are lots of rocks in the background", ["r"])
        self.assertEqual(kinds(result), [("global", "The dog is on a rock."),
                                         ("global", "There are lots of rocks in the background.")])

    def test_noun_phrase_and_stays_inside_one_clause(self) -> None:
        result = split_clauses("q", "Make all of the train red and white, and remove grass", ["r"])
        self.assertEqual(kinds(result), [("ref", "Make all of the train red and white."),
                                         ("neg", "The image contains grass.")])
        self.assertEqual(split_clauses("q", "A black and white dog on a sofa", ["r"]).ambiguous_reason,
                         "single_clause")

    def test_quantified_removal_is_relative_not_absence(self) -> None:
        result = split_clauses("q", "Remove one cheetah and have it facing the other direction.", ["r"])
        self.assertEqual([kind for kind, _ in kinds(result)], ["ref", "ref"])

    def test_framing_and_sentence_breaks(self) -> None:
        result = split_clauses("q", "Target image had no woman. Dogs run on a beach", ["r"])
        self.assertEqual(kinds(result), [("neg", "The image contains woman."), ("global", "Dogs run on a beach.")])

    def test_unsafe_or_negated_or_too_long_text_stays_holistic(self) -> None:
        self.assertEqual(split_clauses("q", "Add a cat or a dog and make it red", ["r"]).ambiguous_reason,
                         "unsafe_scope_word")
        self.assertEqual(split_clauses("q", "The dog is not sitting and add grass", ["r"]).ambiguous_reason,
                         "negated_statement")
        long = "Add a cat, add a dog, add a cow, add a pig, add a hen"
        self.assertEqual(split_clauses("q", long, ["r"]).ambiguous_reason, "too_many_clauses")
        self.assertEqual(split_clauses("q", "Add a cat and remove the dog", []).ambiguous_reason,
                         "no_reference_image")

    def test_multi_image_queries(self) -> None:
        roles = split_clauses("q", "Use color from image 1 and keep shape from image 2", ["a", "b"])
        self.assertEqual(roles.splitter_config_id, SPLITTER_ID)
        self.assertEqual([c.reference_id for c in roles.conditions], ["a", "b"])
        unclear = split_clauses("q", "Make it a bedroom and keep the same colors", ["a", "b"])
        self.assertEqual(unclear.ambiguous_reason, "relative_clause_without_image_role")
        absolute = split_clauses("q", "A bedroom with a lamp and remove the rug", ["a", "b"])
        self.assertEqual([kind for kind, _ in kinds(absolute)], ["global", "neg"])

    def test_splitter_is_chosen_by_config(self) -> None:
        self.assertIs(splitter_for({}), split_conditions)
        self.assertIs(splitter_for({"condition_scoring": {"splitter": "clauses"}}), split_clauses)
        with self.assertRaises(ValueError):
            splitter_for({"condition_scoring": {"splitter": "llm"}})
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        base = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf-8"))
        self.assertIs(splitter_for(cfg), split_clauses)
        cfg["condition_scoring"].pop("splitter")
        cfg["project"]["name"] = base["project"]["name"]
        self.assertEqual(cfg, base)  # only the splitter differs from the holistic config


def record(text: str) -> Stage1Record:
    return Stage1Record(
        query_id="q", reference_ids=["r"], reference_paths=["r.png"], canonical_text=text,
        removed_concepts=[], is_multi_image=False, has_negation=False, is_swap_or_remove=False,
        candidate_ids=["a", "b"], candidate_paths=["a.png", "b.png"], stage1_scores=[0.7, 0.6],
        max_ref_sims=[0.1, 0.2], stage1_ms=1.0,
    )


class RerankDetailTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        pipeline = object.__new__(AutonomousCIRPipeline)
        pipeline.reranker_enabled = True
        pipeline.adaptive_gate_enabled = False
        pipeline.gate = None
        pipeline.reranker = Mock()
        pipeline.condition_verifier = ConditionVerifier(pipeline.reranker, self.cfg)
        pipeline.split_conditions = splitter_for(self.cfg)
        self.pipeline = pipeline

    def test_per_condition_detail_holds_raw_scores(self) -> None:
        self.pipeline.reranker.score_candidates.side_effect = [
            np.asarray([0.2, 0.9]), np.asarray([0.5, 0.5]), np.asarray([0.4, 0.4]),
        ]
        probs, count, route, detail = self.pipeline.rerank_record_detail(record("Remove the leash and add grass"))
        self.assertEqual(count, 2)
        self.assertTrue(route.endswith(":per_condition"))
        self.assertEqual(detail["candidate_ids"], ["a", "b"])
        self.assertEqual(detail["holistic"], [0.4, 0.4])
        self.assertEqual(detail["condition_scores"], {"1": [0.8, 0.09999999999999998], "2": [0.5, 0.5]})
        self.assertAlmostEqual(probs["a"], (0.8 * 0.5 * 0.4) ** (1 / 3))
        rebuilt = variant_probs(detail, Variant("geomean", AggregationConfig.from_cfg(
            self.cfg["condition_scoring"]["aggregation"])))
        self.assertAlmostEqual(rebuilt["a"], probs["a"])
        self.assertAlmostEqual(rebuilt["b"], probs["b"])
        calls = self.pipeline.reranker.score_candidates.call_args_list
        self.assertEqual(calls[0].args[0], [])          # removal: global presence check
        self.assertEqual(calls[1].args[0], ["r.png"])   # relative clause: with the reference

    def test_single_clause_detail_is_holistic(self) -> None:
        self.pipeline.reranker.score_candidates.return_value = np.asarray([0.3, 0.7])
        probs, _, route, detail = self.pipeline.rerank_record_detail(record("Make it red"))
        self.assertEqual(probs, {"a": 0.3, "b": 0.7})
        self.assertTrue(route.endswith(":holistic"))
        self.assertEqual(detail["holistic"], [0.3, 0.7])
        self.assertEqual(detail["conditions"]["ambiguous_reason"], "single_clause")
        self.assertNotIn("condition_scores", detail)
        self.pipeline.reranker.score_candidates.assert_called_once()


DETAIL = {
    "candidate_ids": ["a", "b"], "holistic": [0.4, 0.9],
    "conditions": {"query_id": "q", "status": "ok", "source": "auto", "splitter_config_id": CLAUSE_SPLITTER_ID,
                   "conditions": [{"cond_id": "1", "reference_id": None, "text": "x", "required": True, "negated": True},
                                  {"cond_id": "2", "reference_id": "r", "text": "y", "required": True, "negated": False}]},
    "condition_scores": {"1": [0.8, 0.1], "2": [0.5, 0.6]},
}


class ReplayTest(unittest.TestCase):
    def test_variant_probs_by_hand(self) -> None:
        by_name = {v.name: v for v in default_variants()}
        self.assertEqual(variant_probs(DETAIL, by_name[HOLISTIC]), {"a": 0.4, "b": 0.9})
        self.assertAlmostEqual(variant_probs(DETAIL, by_name["geomean+h+s0.5"])["a"], 0.16 ** (1 / 3))
        self.assertAlmostEqual(variant_probs(DETAIL, by_name["mean+h+s0.5"])["a"], (0.8 + 0.5 + 0.4) / 3)
        self.assertAlmostEqual(variant_probs(DETAIL, by_name["min+h+s0.5"])["b"], 0.1)
        self.assertAlmostEqual(variant_probs(DETAIL, by_name["geomean+noh+s0.5"])["a"], math.sqrt(0.4))
        holistic_only = {"candidate_ids": ["a"], "holistic": [0.25], "conditions": {}}
        self.assertEqual(variant_probs(holistic_only, by_name["min+noh+s0.5"]), {"a": 0.25})

    def test_replay_and_compare(self) -> None:
        rec = record("Remove x and add y")
        variants = [Variant(HOLISTIC, None), Variant("min", AggregationConfig(method="min"))]
        fusion = {"rerank_weight_alpha": 1.0, "negation_boost_penalty": 0.0}
        rankings = replay({"q": rec}, {"q": DETAIL}, fusion, 2, variants)
        self.assertEqual(sorted(rankings), ["holistic/fused", "holistic/verifier", "min/fused", "min/verifier"])
        self.assertEqual(rankings["holistic/verifier"][0].ranked_image_ids, ["b", "a"])
        self.assertEqual(rankings["min/verifier"][0].ranked_image_ids, ["a", "b"])  # min: a 0.4, b 0.1
        qrels = {"q": RelevanceJudgment("q", {"a"})}
        report = compare(rankings, qrels, {"all": {"q"}}, baseline="holistic/verifier", samples=50)
        row = report["all"]["rankings"]["min/verifier"]
        self.assertEqual(row["metrics"]["Recall@1"], 1.0)
        self.assertEqual(row["vs_holistic/verifier_AP@10"]["mean_diff"], 0.5)

    def test_paired_bootstrap(self) -> None:
        result = paired_bootstrap({"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 1.0}, samples=200)
        self.assertEqual((result["queries"], result["wins"], result["losses"]), (2, 1, 0))
        self.assertAlmostEqual(result["mean_diff"], 0.5)
        self.assertLessEqual(result["ci95_low"], 0.5)
        self.assertEqual(paired_bootstrap({}, {"x": 1.0}), {"queries": 0})


class CompareNotebookTest(unittest.TestCase):
    def test_cirr_compare_notebook_is_offline_and_bundles_the_config(self) -> None:
        import build_cirr_condition_compare as compare_builder

        with tempfile.TemporaryDirectory() as folder:
            compare_builder.main(["--output", folder, "--owner", "me", "--query-limit", "8"])
            out = Path(folder) / compare_builder.RUN_SLUG
            meta = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["dataset_sources"], ["anhngzv/cirr-cir"])
            self.assertEqual(meta["kernel_sources"], ["me/cs419-shared-qwen-inputs"])
            cells = json.loads((out / f"{compare_builder.RUN_SLUG}.ipynb").read_text(encoding="utf-8"))["cells"]
            settings = "".join(next(c for c in cells if c["id"] == "settings")["source"])
            self.assertIn("QUERY_LIMIT = 8", settings)
            self.assertIn("configs/shared_qwen_per_condition.yaml", settings)

    def test_pinpoint_run_bundles_the_chosen_config(self) -> None:
        import build_pinpoint_shared_qwen as builder
        from scripts.score_pinpoint import embedded_source_sha

        with tempfile.TemporaryDirectory() as folder:
            builder.main(["--output", folder, "--owner", "me", "--slug", "pp",
                          "--config", "configs/shared_qwen_per_condition.yaml"])
            cells = json.loads((Path(folder) / "pp" / "pp.ipynb").read_text(encoding="utf-8"))["cells"]
            source = "".join("".join(c["source"]) for c in cells)
            self.assertIn("CONFIG = 'configs/shared_qwen_per_condition.yaml'", source)
            self.assertIn(f"SOURCE_SHA = '{embedded_source_sha('configs/shared_qwen_per_condition.yaml')}'", source)
            with self.assertRaises(SystemExit):
                builder.main(["--output", folder, "--config", "configs/missing.yaml"])
        # Passing the default config again does not change the bundle (it is stored once),
        # so holistic runs keep the source sha they had before --config existed.
        from build_shared_qwen_notebook import source_bundle

        self.assertEqual(source_bundle((ROOT / "configs/shared_qwen_huy_phuc.yaml",))[1], source_bundle()[1])
        self.assertNotEqual(embedded_source_sha(), embedded_source_sha("configs/shared_qwen_per_condition.yaml"))


if __name__ == "__main__":
    unittest.main()
