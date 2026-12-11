"""Tests for the hand-off schemas, per-condition verifier and verifier evaluation."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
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

from scripts import eval_verifier, score_verifier_cache
from scripts.run_demo_check import generate_demo_dataset
from src.data.handoff import (
    Condition,
    ConditionSet,
    DevLabel,
    HandoffError,
    NearMiss,
    ShortlistCandidate,
    ShortlistEntry,
    VerifierScore,
    check_meta,
    read_labels,
    read_verifier,
    write_meta,
    write_records,
)
from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError
from src.evaluation.verifier_eval import PairCase, paired_delta, pairwise_preference, reaggregate
from src.models.condition_verifier import (
    AggregationConfig,
    ConditionVerifier,
    aggregate,
    uncertain_ids,
    verifier_fingerprint,
)
from src.models.reranker import CrossModalReranker

CONFIG = ROOT / "configs" / "verifier_per_condition_fp16.yaml"


def _cond(cid: str, ref: str | None, required: bool = True, negated: bool = False) -> Condition:
    return Condition(cond_id=cid, reference_id=ref, text=f"text {cid}", required=required, negated=negated)


def _entry(qid: str, refs: list[str], cands: list[str], pool: str = "p0") -> ShortlistEntry:
    return ShortlistEntry(
        pool_id=pool, query_id=qid, reference_ids=refs, modification_text="make it red",
        gallery_id="demo", method="A0", route="composed", config_id="cfg",
        candidates=[ShortlistCandidate(c, i + 1, 0.9 - 0.01 * i, max_ref_sim=0.5) for i, c in enumerate(cands)],
    )


class TestAggregation(unittest.TestCase):
    CONDS = [_cond("a", "r1"), _cond("b", "r2"), _cond("s", None, required=False)]
    SAT = {"a": 0.8, "b": 0.2, "s": 0.5}

    def test_min_ignores_soft_and_includes_holistic(self) -> None:
        cfg = AggregationConfig("min", include_holistic=True)
        self.assertAlmostEqual(aggregate(self.SAT, self.CONDS, 0.9, cfg), 0.2)
        self.assertAlmostEqual(aggregate({"a": 0.8, "b": 0.7, "s": 0.0}, self.CONDS, 0.6, cfg), 0.6)

    def test_weighted_mean(self) -> None:
        cfg = AggregationConfig("mean", include_holistic=False, soft_weight=0.5)
        # (0.8 + 0.2 + 0.5 * 0.5) / 2.5 = 0.5
        self.assertAlmostEqual(aggregate(self.SAT, self.CONDS, None, cfg), 0.5)

    def test_weighted_geomean(self) -> None:
        cfg = AggregationConfig("geomean", include_holistic=True, soft_weight=0.5)
        # exp((ln .8 + ln .2 + .5 ln .5 + ln .4) / 3.5)
        expected = math.exp((math.log(0.8) + math.log(0.2) + 0.5 * math.log(0.5) + math.log(0.4)) / 3.5)
        self.assertAlmostEqual(aggregate(self.SAT, self.CONDS, 0.4, cfg), expected, places=6)

    def test_uncertain_floor_and_band(self) -> None:
        sat = {"a": 0.45, "b": 0.9}
        conds = [_cond("a", "r1"), _cond("b", "r2")]
        self.assertEqual(uncertain_ids(sat, 0.1), ["a"])
        cfg = AggregationConfig("min", include_holistic=False, uncertain_floor=0.6)
        self.assertAlmostEqual(aggregate(sat, conds, None, cfg), 0.6)
        self.assertEqual(AggregationConfig("min", False, uncertain_floor=0.6).name, "min+noh+s0.5+f0.6")

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AggregationConfig("max")
        with self.assertRaises(ValueError):
            aggregate({"a": 0.5}, [_cond("a", None)], None, AggregationConfig("mean", include_holistic=True))


class _FixedReranker(CrossModalReranker):
    """Records calls; returns P(yes) = 0.9 for 'yes*' candidates, 0.1 otherwise."""

    def __init__(self) -> None:
        super().__init__(model_name="lightweight_local_reranker")
        self.calls: list[tuple[list[str], str, str | None]] = []

    def score_candidates(self, reference_paths, modification_text, candidate_paths,
                         removed_concepts=None, instruction=None):  # type: ignore[override]
        self.calls.append((list(reference_paths), modification_text, instruction))
        return np.asarray([0.9 if Path(c).name.startswith("yes") else 0.1 for c in candidate_paths])


class TestConditionVerifier(unittest.TestCase):
    def test_one_call_per_condition_with_its_reference_and_negation(self) -> None:
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        rr = _FixedReranker()
        cv = ConditionVerifier(rr, cfg)
        cs = ConditionSet("q", "ok", "auto", "rules", [_cond("c1", "A"), _cond("c2", None, negated=True)])
        out = cv.score_conditions(cs, {"A": "/a.png", "B": "/b.png"}, ["yes1.png", "no1.png"])
        np.testing.assert_allclose(out["c1"], [0.9, 0.1])
        np.testing.assert_allclose(out["c2"], [0.1, 0.9])  # negated: 1 - P(yes)
        self.assertEqual(rr.calls[0][0], ["/a.png"])
        self.assertEqual(rr.calls[0][2], cv.instruction_with_reference)
        self.assertEqual(rr.calls[1][0], [])
        self.assertEqual(rr.calls[1][2], cv.instruction_global)
        with self.assertRaises(ValueError):
            cv.score_conditions(ConditionSet("q", "ambiguous", "auto", "r", [], "x"), {}, ["yes.png"])

    def test_messages_use_override_and_allow_text_only(self) -> None:
        rr = CrossModalReranker(model_name="lightweight_local_reranker")
        msgs = rr.build_messages([], "there is a cushion", "/c.png", instruction="CUSTOM")
        texts = [part.get("text") for part in msgs[1]["content"]]
        self.assertEqual(texts[0], "<Instruct>: CUSTOM")
        self.assertEqual(sum(part["type"] == "image" for part in msgs[1]["content"]), 1)
        default = rr.build_messages(["/r.png"], "t", "/c.png")
        self.assertEqual(default[1]["content"][0]["text"], "<Instruct>: " + rr.instruction)

    def test_fingerprint_depends_on_templates_not_aggregation(self) -> None:
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        base = verifier_fingerprint(cfg, "per_condition")
        cfg["condition_scoring"]["aggregation"]["method"] = "min"
        self.assertEqual(verifier_fingerprint(cfg, "per_condition"), base)
        cfg["condition_scoring"]["instruction_global"] = "other"
        self.assertNotEqual(verifier_fingerprint(cfg, "per_condition"), base)
        self.assertNotEqual(verifier_fingerprint(cfg, "holistic"), base)


class TestHandoffSchemas(unittest.TestCase):
    def test_shortlist_validation(self) -> None:
        _entry("q", ["r"], ["a", "b"]).validate()
        bad = _entry("q", ["r"], ["a", "r"])
        with self.assertRaises(HandoffError):
            bad.validate()
        bad = _entry("q", ["r"], ["a", "b"])
        bad.candidates[1].rank = 3
        with self.assertRaises(HandoffError):
            bad.validate()
        bad = _entry("q", ["r"], ["a"])
        bad.candidates[0].rrf = 0.1  # A0 has no RRF score
        with self.assertRaises(HandoffError):
            bad.validate()

    def test_conditions_must_point_to_query_references(self) -> None:
        cs = ConditionSet("q", "ok", "auto", "rules", [_cond("c1", "X")])
        cs.validate()
        with self.assertRaises(HandoffError):
            cs.validate(reference_ids=["A", "B"])
        with self.assertRaises(HandoffError):
            ConditionSet("q", "ambiguous", "auto", "rules", [_cond("c1", None)], "x").validate()

    def test_labels_refuse_group_in_tune_and_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            write_records(path, [
                DevLabel("q1", "tune", "g1", ["a"]),
                DevLabel("q2", "holdout", "g1", ["b"]),
            ])
            with self.assertRaises(HandoffError):
                read_labels(path)

    def test_meta_detects_edited_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            write_records(path, [_entry("q", ["r"], ["a"])])
            write_meta(path, 1)
            check_meta(path)
            path.write_text(path.read_text(encoding="utf-8").replace("0.9", "0.8"), encoding="utf-8")
            with self.assertRaises(HandoffError):
                check_meta(path)


class TestVerifierMetrics(unittest.TestCase):
    def test_pairwise_win_tie_loss(self) -> None:
        scores = {"q1": {"p": 0.9, "n1": 0.5, "n2": 0.9, "n3": 0.95}}
        cases = [
            PairCase("q1", "p", "n1", "only_A"),
            PairCase("q1", "p", "n2", "only_B"),
            PairCase("q1", "p", "n3", "only_B"),
            PairCase("q1", "p", "missing", "only_A"),
        ]
        res = pairwise_preference(scores, cases).to_dict()
        self.assertEqual((res["n_pairs"], res["unscored_pairs"]), (3, 1))
        self.assertAlmostEqual(res["win_rate"], 0.3333)
        self.assertAlmostEqual(res["tie_rate"], 0.3333)
        self.assertEqual(res["by_violation"]["only_B"]["n"], 2)

    def test_paired_delta_counts_and_group_ci(self) -> None:
        a = {"q1": 0.5, "q2": 0.5, "q3": 1.0}
        b = {"q1": 1.0, "q2": 0.5, "q3": 0.5}
        d = paired_delta(a, b)
        self.assertAlmostEqual(d.delta, 0.0)
        self.assertEqual((d.improved, d.worse, d.same), (1, 1, 1))
        self.assertIsNone(d.ci_low)  # too few groups for an interval
        many_a = {f"q{i}": 0.0 for i in range(20)}
        many_b = {f"q{i}": 1.0 for i in range(20)}
        d = paired_delta(many_a, many_b, n_boot=200)
        self.assertEqual((d.ci_low, d.ci_high), (1.0, 1.0))
        d = paired_delta(many_a, many_b, group_of={f"q{i}": "g" for i in range(20)})
        self.assertEqual(d.n_groups, 1)

    def test_reaggregate_keeps_fallback_holistic(self) -> None:
        common = dict(batch_id="b", pool_id="p", stage1_rank=1, scoring="per_condition", model="m",
                      config_id="c", n_calls=1, score_ms=1.0)
        rows = [
            VerifierScore(query_id="q", candidate_id="x", score=0.3, holistic_score=0.6,
                          condition_scores={"c1": 0.3}, aggregation="min+h", **common),
            VerifierScore(query_id="q2", candidate_id="y", score=0.7, holistic_score=0.7, fallback=True, **common),
        ]
        out = reaggregate(rows, {}, AggregationConfig("mean", include_holistic=True))
        self.assertAlmostEqual(out["q"]["x"], 0.45)
        self.assertAlmostEqual(out["q2"]["y"], 0.7)


class TestVerifierCLIs(unittest.TestCase):
    """End to end on the synthetic demo set with the CPU stand-in reranker."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._old = os.environ.get(DatasetSplitGuard.REGISTRY_ENV_VAR)
        os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = str(self.tmp / "registry.json")
        self.data = generate_demo_dataset(self.tmp / "demo")
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        cfg["reranker"]["model_name"] = "lightweight_local_reranker"
        self.cfg = self.tmp / "cfg.yaml"
        self.cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        corpus = [c["image_id"] for c in json.loads((self.data / "corpus.json").read_text(encoding="utf-8"))]
        queries = json.loads((self.data / "queries.json").read_text(encoding="utf-8"))
        entries = []
        for q in queries:
            cands = [c for c in corpus if c not in q["reference_ids"]]
            e = _entry(q["query_id"], q["reference_ids"], cands, pool="a0_demo")
            e.modification_text = q["modification_text"]
            entries.append(e)
        self.shortlist = self.tmp / "shortlist__a0_demo.jsonl"
        write_meta(self.shortlist, write_records(self.shortlist, entries), kind="shortlist")

        self.conditions = self.tmp / "conditions__rules_v1.jsonl"
        write_records(self.conditions, [ConditionSet(
            "q3_multi_image", "ok", "auto", "rules_v1",
            [Condition("c1", "img_red_plain", "the item has the same color as in this image", True, False),
             Condition("c2", "img_white_vblack_1", "the item has the same stripe pattern as in this image", True, False),
             Condition("c3", None, "there are horizontal stripes", True, True)],
        )])
        write_meta(self.conditions, 1, kind="conditions")

        self.labels = self.tmp / "labels.jsonl"
        write_records(self.labels, [
            DevLabel("q3_multi_image", "tune", "g3", ["img_red_vwhite"],
                     [NearMiss("img_purple_vwhite", "only_B", ["c1"]), NearMiss("img_white_vblack_2", "only_B", ["c1"])]),
            DevLabel("q1_imperative", "tune", "g1", ["img_white_vblack_1", "img_white_vblack_2"],
                     [NearMiss("img_white_hblack", "other")]),
            DevLabel("q2_negation", "holdout", "g2", ["img_blue_plain"]),
        ])
        self.out = self.tmp / "verifier"

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop(DatasetSplitGuard.REGISTRY_ENV_VAR, None)
        else:
            os.environ[DatasetSplitGuard.REGISTRY_ENV_VAR] = self._old
        self._tmp.cleanup()

    def _score(self, *extra: str) -> list[Path]:
        return score_verifier_cache.main([
            "--config", str(self.cfg), "--shortlist", str(self.shortlist), "--conditions", str(self.conditions),
            "--data-dir", str(self.data), "--batch", "demo", "--out-dir", str(self.out), *extra,
        ])

    def test_strict_mode_refuses_stand_in_reranker(self) -> None:
        from src.pipeline.cir_pipeline import FallbackModelError

        with self.assertRaises(FallbackModelError):
            self._score()

    def test_meta_records_offline_model_revisions(self) -> None:
        from src.data.handoff import meta_path

        revs = {"Qwen/Qwen3-VL-Reranker-2B": "abc123"}
        old = os.environ.get("CS419_MODEL_REVISIONS")
        os.environ["CS419_MODEL_REVISIONS"] = json.dumps(revs)
        try:
            hol = self._score("--allow-fallback", "--scoring", "holistic", "--limit", "1")[0]
        finally:
            if old is None:
                os.environ.pop("CS419_MODEL_REVISIONS", None)
            else:
                os.environ["CS419_MODEL_REVISIONS"] = old
        meta = json.loads(meta_path(hol).read_text(encoding="utf-8"))
        self.assertEqual(meta["model_revisions"], revs)

    def test_score_resume_and_evaluate(self) -> None:
        hol, per = self._score("--allow-fallback")
        self.assertTrue(hol.name.endswith("_FALLBACK.jsonl"))
        rows = read_verifier([hol, per])
        n_corpus = len(json.loads((self.data / "corpus.json").read_text(encoding="utf-8")))
        n_cands = (n_corpus - 1) * 3 + (n_corpus - 2)  # 3 single-reference queries + 1 two-reference
        self.assertEqual(len(rows), 2 * n_cands)
        per_rows = [r for r in rows if r.scoring == "per_condition"]
        multi = [r for r in per_rows if r.query_id == "q3_multi_image"]
        self.assertTrue(all(not r.fallback and set(r.condition_scores) == {"c1", "c2", "c3"} for r in multi))
        self.assertTrue(all(r.n_calls == 4 for r in multi))
        self.assertTrue(all(r.fallback and r.score == r.holistic_score for r in per_rows if r.query_id != "q3_multi_image"))
        self.assertTrue(all(r.model_fallback for r in rows))
        self.assertTrue(check_meta(per)["complete"])

        before = per.read_bytes()
        self._score("--allow-fallback")  # resume: nothing left to score
        self.assertEqual(per.read_bytes(), before)

        with self.assertRaises(SystemExit):  # stand-in scores never feed a conclusion by default
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist),
                                "--verifier", str(hol), str(per), "--labels", str(self.labels),
                                "--out-dir", str(self.tmp / "eval")])
        out = eval_verifier.main([
            "--config", str(self.cfg), "--shortlist", str(self.shortlist), "--verifier", str(hol), str(per),
            "--conditions", str(self.conditions), "--labels", str(self.labels), "--subset", "tune",
            "--sweep", "--allow-fallback", "--out-dir", str(self.tmp / "eval"),
        ])
        report = json.loads((out / "verifier_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["n_queries"], 2)
        self.assertEqual(report["n_pairs"], 4)
        self.assertEqual(report["subset_sizes"]["role_resolved"], 1)
        self.assertEqual([r["method"] for r in report["results"]], ["stage1", "holistic", "per_condition"])
        self.assertEqual(len(report["sweep"]), 12)
        self.assertTrue(report["debug_fallback_models"])
        self.assertIn("per_condition_vs_holistic/all", report["comparisons_ap10_fused"])

        with self.assertRaises(SystemExit):  # no tuning on holdout
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist),
                                "--verifier", str(hol), str(per), "--labels", str(self.labels),
                                "--subset", "holdout", "--sweep", "--allow-fallback",
                                "--out-dir", str(self.tmp / "eval2")])

    def test_dataset_qrels_without_labels(self) -> None:
        hol, = self._score("--allow-fallback", "--scoring", "holistic")
        out = eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist),
                                  "--verifier", str(hol), "--data-dir", str(self.data),
                                  "--allow-fallback", "--out-dir", str(self.tmp / "eval")])
        report = json.loads((out / "verifier_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["n_queries"], 4)
        self.assertTrue(report["label_source"].startswith("dataset_qrels"))

    def test_partial_scoring_only_compares_scored_queries(self) -> None:
        hol, = self._score("--allow-fallback", "--scoring", "holistic", "--limit", "2")
        self.assertFalse(check_meta(hol)["complete"])
        out = eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist),
                                  "--verifier", str(hol), "--data-dir", str(self.data),
                                  "--allow-fallback", "--out-dir", str(self.tmp / "eval")])
        report = json.loads((out / "verifier_report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["n_queries"], report["excluded_not_fully_scored"]), (2, 2))

    def test_stage1_cache_converts_to_shortlist(self) -> None:
        from scripts import stage1_to_shortlist
        from src.data.handoff import file_sha256, read_shortlist
        from src.pipeline.stages import Stage1Record

        work = self.tmp / "work"
        work.mkdir()
        rec = Stage1Record("q1_imperative", ["img_white_plain"], ["/x"], "add black vertical stripes", [], False,
                           False, False, ["img_white_vblack_1", "img_solid_black"], ["/a", "/b"], [0.8, 0.7],
                           [0.4, 0.97], stage1_ms=12.0)
        (work / "stage1.jsonl").write_text(rec.to_json() + "\n", encoding="utf-8")
        meta = {"stage1_run_id": file_sha256(work / "stage1.jsonl"), "stage1_fingerprint": "f" * 16,
                "dataset_type": "cirr", "run_config": {"split": "val"}, "fallback_components": []}
        (work / "stage1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        out = stage1_to_shortlist.main(["--work-dir", str(work), "--pool-id", "a0_t", "--data-dir", str(self.data),
                                        "--out", str(self.tmp / "s.jsonl")])
        check_meta(out)
        e = read_shortlist(out)["q1_imperative"]
        self.assertEqual(e.modification_text, "Add black vertical stripes")  # original text restored
        self.assertEqual([(c.id, c.rank, c.max_ref_sim) for c in e.candidates],
                         [("img_white_vblack_1", 1, 0.4), ("img_solid_black", 2, 0.97)])

        meta["fallback_components"] = ["backbone: lightweight_local"]
        (work / "stage1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(SystemExit):
            stage1_to_shortlist.main(["--work-dir", str(work), "--pool-id", "a0_t", "--out", str(self.tmp / "t.jsonl")])

    def test_registered_eval_only_images_are_refused(self) -> None:
        # Layer 3: a gallery re-packaged under a harmless name is still caught by its image ids.
        ids = [c["image_id"] for c in json.loads((self.data / "corpus.json").read_text(encoding="utf-8"))]
        DatasetSplitGuard.register_eval_only(self.tmp / "elsewhere", ids)
        with self.assertRaises(PinPointTrainingViolationError):
            self._score("--allow-fallback")

    def test_eval_refuses_registered_eval_only_images(self) -> None:
        hol, = self._score("--allow-fallback", "--scoring", "holistic")
        ids = [c["image_id"] for c in json.loads((self.data / "corpus.json").read_text(encoding="utf-8"))]
        DatasetSplitGuard.register_eval_only(self.tmp / "elsewhere", ids)
        with self.assertRaises(PinPointTrainingViolationError):
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist), "--verifier",
                                str(hol), "--labels", str(self.labels), "--allow-fallback",
                                "--out-dir", str(self.tmp / "eval")])

    def test_eval_needs_the_conditions_file_used_for_scoring(self) -> None:
        hol, per = self._score("--allow-fallback")
        with self.assertRaises(SystemExit):
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist), "--verifier",
                                str(hol), str(per), "--labels", str(self.labels), "--allow-fallback",
                                "--out-dir", str(self.tmp / "eval")])

    def test_gold_conditions_need_explicit_diagnostic_flag(self) -> None:
        gold = self.tmp / "conditions__gold.jsonl"
        write_records(gold, [ConditionSet("q3_multi_image", "ok", "gold", "bao_v1",
                                          [Condition("c1", "img_red_plain", "same color", True, False)])])
        write_meta(gold, 1)
        args = ["--config", str(self.cfg), "--shortlist", str(self.shortlist), "--conditions", str(gold),
                "--data-dir", str(self.data), "--batch", "g", "--out-dir", str(self.out), "--allow-fallback"]
        with self.assertRaises(SystemExit):
            score_verifier_cache.main(args)
        hol, per = score_verifier_cache.main([*args, "--gold-diagnostic"])
        self.assertEqual(check_meta(per)["conditions_source"], "gold")
        with self.assertRaises(SystemExit):  # gold conditions never drive the aggregation choice
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist), "--verifier",
                                str(hol), str(per), "--labels", str(self.labels), "--sweep", "--allow-fallback",
                                "--out-dir", str(self.tmp / "eval")])

    def test_cache_must_match_shortlist_and_config(self) -> None:
        hol, = self._score("--allow-fallback", "--scoring", "holistic")
        cfg = yaml.safe_load(self.cfg.read_text(encoding="utf-8"))
        cfg["reranker"]["max_pixels"] = 100_000
        other = self.tmp / "other.yaml"
        other.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with self.assertRaises(SystemExit):  # resuming the batch with another config
            score_verifier_cache.main(["--config", str(other), "--shortlist", str(self.shortlist),
                                       "--data-dir", str(self.data), "--batch", "demo", "--scoring", "holistic",
                                       "--out-dir", str(self.out), "--allow-fallback"])
        entries = list(json.loads(l) for l in self.shortlist.read_text(encoding="utf-8").splitlines())
        other_sl = self.tmp / "shortlist__other.jsonl"
        write_records(other_sl, [ShortlistEntry.from_dict(e) for e in entries[:2]])
        write_meta(other_sl, 2)
        with self.assertRaises(SystemExit):  # evaluating a cache against another shortlist
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(other_sl), "--verifier", str(hol),
                                "--data-dir", str(self.data), "--allow-fallback", "--out-dir", str(self.tmp / "e")])
        with self.assertRaises(SystemExit):  # CIRR-style sweep without the tune manifest
            eval_verifier.main(["--config", str(self.cfg), "--shortlist", str(self.shortlist), "--verifier", str(hol),
                                "--data-dir", str(self.data), "--sweep", "--allow-fallback",
                                "--out-dir", str(self.tmp / "e")])

    def test_pinpoint_data_is_refused(self) -> None:
        pin = self.tmp / "pinpoint_copy"
        pin.mkdir()
        with self.assertRaises(PinPointTrainingViolationError):
            score_verifier_cache.main([
                "--config", str(self.cfg), "--shortlist", str(self.shortlist), "--data-dir", str(pin),
                "--batch", "x", "--out-dir", str(self.out), "--allow-fallback",
            ])


class TestKaggleOfflinePackaging(unittest.TestCase):
    """Internet-off GPU kernels (e.g. a competition-only accelerator) read deps from a kernel output."""

    @staticmethod
    def _embedded(script: Path) -> dict:
        import ast

        for node in ast.parse(script.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "EMBEDDED_JOB":
                return json.loads(node.value.args[0].value)
        raise AssertionError(f"no EMBEDDED_JOB in {script}")

    def test_offline_verifier_bundle(self) -> None:
        from scripts.kaggle_package import main as package

        with tempfile.TemporaryDirectory() as tmp:
            out = package([
                "--username", "someone", "--name", "probe", "--config", "configs/verifier_per_condition.yaml",
                "--job", "verifier", "--scoring", "holistic", "--limit", "4", "--machine-shape", "NvidiaRtxPro6000",
                "--competition", "some-competition", "--offline-deps", "someone/deps", "--out", tmp,
            ])
            meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["machine_shape"], "NvidiaRtxPro6000")
            self.assertEqual(meta["competition_sources"], ["some-competition"])
            self.assertEqual(meta["kernel_sources"], ["someone/deps"])
            job = json.loads((out / "kernel" / "job.json").read_text(encoding="utf-8"))
            self.assertTrue(job["offline"])
            # Kaggle uploads only the code file: the job must travel inside it.
            self.assertEqual(self._embedded(out / "kernel" / "kernel_entry.py"), job)
            with self.assertRaisesRegex(SystemExit, "owner"):
                package(["--username", "u", "--name", "j", "--config", "configs/verifier_per_condition.yaml",
                         "--job", "verifier", "--offline-deps", "noslash", "--out", tmp])

    def test_online_bundle_keeps_internet(self) -> None:
        from scripts.kaggle_package import main as package

        with tempfile.TemporaryDirectory() as tmp:
            out = package(["--username", "u", "--name", "j", "--config", str(CONFIG.relative_to(ROOT)),
                           "--job", "verifier", "--out", tmp])
            meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["enable_internet"])
            self.assertEqual((meta["competition_sources"], meta["kernel_sources"]), ([], []))
            self.assertFalse(self._embedded(out / "kernel" / "kernel_entry.py")["offline"])

    def test_deps_bundle_lists_config_models_and_pins(self) -> None:
        import importlib.util

        from scripts.kaggle_package import main as package

        spec = importlib.util.spec_from_file_location("kernel_entry", ROOT / "kaggle" / "kernel_entry.py")
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with tempfile.TemporaryDirectory() as tmp:
            out = package(["--username", "u", "--name", "deps", "--config", "configs/verifier_per_condition.yaml",
                           "--job", "deps", "--kernel-slug", "deps", "--out", tmp])
            meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["code_file"], meta["enable_gpu"], meta["enable_internet"]),
                             ("offline_deps.py", False, True))
            job = self._embedded(out / "kernel" / "offline_deps.py")
            self.assertEqual(job["models"], ["BAAI/BGE-VL-large", "Qwen/Qwen3-VL-Reranker-2B"])
            self.assertEqual(job["pinned"], entry.PINNED)
            self.assertFalse((out / "code").exists())

    def test_kernel_joins_the_mirror_cirr_layout(self) -> None:
        import importlib.util
        from unittest import mock

        spec = importlib.util.spec_from_file_location("kernel_entry", ROOT / "kaggle" / "kernel_entry.py")
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "input" / "cirr-cir" / "CIRR"
            for d in ("cirr/captions", "cirr/image_splits", "dev", "test1"):
                (mirror / d).mkdir(parents=True)
            view = Path(tmp) / "view"
            with mock.patch.object(entry, "INPUT", Path(tmp) / "input"), \
                    mock.patch.object(entry, "Path", side_effect=lambda *a: view if a == ("/tmp/cirr_view",) else Path(*a)):
                try:
                    root = entry._cirr_root()
                except OSError as exc:  # Windows without symlink rights
                    self.skipTest(f"symlinks unavailable: {exc}")
            self.assertEqual(root, view)
            self.assertEqual(sorted(p.name for p in view.iterdir()), ["captions", "dev", "image_splits", "test1"])
            self.assertEqual((view / "captions").resolve(), (mirror / "cirr" / "captions").resolve())

    def test_bf16_config_differs_from_fp16_only_in_dtype(self) -> None:
        fp16 = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        bf16 = yaml.safe_load((ROOT / "configs" / "verifier_per_condition.yaml").read_text(encoding="utf-8"))
        self.assertEqual((bf16["retriever"]["dtype"], bf16["reranker"]["dtype"]), ("bfloat16", "bfloat16"))
        for cfg in (fp16, bf16):
            cfg["retriever"].pop("dtype"), cfg["reranker"].pop("dtype")
        self.assertEqual(fp16, bf16)


if __name__ == "__main__":
    unittest.main()
