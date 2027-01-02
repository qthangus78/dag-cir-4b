from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
from round_scores import SEARCH, fill, shared_queries
from score_third_round import order, rankings


class RoundScoreTests(unittest.TestCase):
    def test_third_round_uses_fixed_fusion_and_cosine_tie_break(self) -> None:
        cosine = np.array([0.9, 0.5])
        self.assertEqual(order(cosine, np.array([0.2, 0.6]), np.zeros(2), False), [1, 0])
        self.assertEqual(order(cosine, np.array([0.2, 0.45]), np.zeros(2), False), [0, 1])

    def test_near_copy_is_penalised(self) -> None:
        self.assertEqual(order(np.array([0.9, 0.8]), np.array([0.6, 0.6]), np.array([0.99, 0.1]), False), [1, 0])

    def test_rankings_map_positions_to_ids(self) -> None:
        pools = dict(ids=np.array(["q"]), r=np.array([[2, 0]]), s=np.array([[0.1, 0.9]]),
                     p=np.array([[0.5, 0.5]]), nr=np.zeros((1, 2)), swap=np.array([False]))
        self.assertEqual(rankings(pools, ["a", "b", "c"]), {"q": ["a", "c"]})

    def test_original_search_settings(self) -> None:
        self.assertEqual(SEARCH, dict(first=50, new=20, pull=.25, top=10, min_p=.5, cosine="original"))

    def test_shared_photo_counts_include_multi_photo_uses(self) -> None:
        rows = [dict(query_id="a", reference_ids=["x"]), dict(query_id="b", reference_ids=["x", "y"])]
        self.assertEqual(shared_queries(rows, 1), ["a"])
        self.assertEqual(shared_queries(rows, 2), [])

    @patch("embed_lora_pinpoint.unpack")
    def test_cache_survives_second_round(self, unpack: Mock) -> None:
        view = SimpleNamespace(p_yes={("q", "old"): .8})
        record = SimpleNamespace(query_id="q", candidate_ids=["old", "new"])
        scorer = Mock()
        scorer.score.return_value = {("q", "new"): .4}
        with TemporaryDirectory() as temp:
            p = Path(temp)
            args = (view, [record], scorer, p, p, p / "scores.jsonl", "test")
            self.assertEqual(fill(*args), 1)
            self.assertEqual(fill(*args), 0)
            scorer.score.assert_called_once_with([(record, [1])])
            unpack.assert_called_once_with(p, {"new"}, p)
            self.assertEqual(view.p_yes[("q", "old")], .8)


class V12DValidationRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import v12d_val_rounds as val
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "transformers", "peft"}:
                raise unittest.SkipTest(str(exc)) from exc
            raise
        cls.val = val

    def test_second_search_rescue_and_miss(self) -> None:
        ids = list(map(str, range(70)))
        probs = {i: 0.99 if i == "51" else 0.95 for i in ids}
        result = self.val.errors({"positive_ids": ["51"]}, ids, probs, ["0", "51"])
        self.assertEqual(result["new20_only_to_top10"], 1)
        self.assertEqual(result["rerank1_lost_fusion"], 1)
        self.assertEqual(result["small_gap_2to5"], 1)
        miss = self.val.errors({"positive_ids": ["absent"]}, ids, probs, ids[:50])
        self.assertEqual(miss["no_hit"], 1)
        self.assertEqual(miss["fused_out10_with_hit"], 0)

    def test_scale_keeps_all_candidates_and_first_round_scores(self) -> None:
        from src.pipeline.stages import Stage1Record

        ids = list(map(str, range(70)))
        scores = [0.9, 0.6] * 25 + [0.1] * 20
        r = Stage1Record("q", ["ref"], ["path"], "a", [], False, False, False, ids, ids, scores, [0.] * 70)
        fixed = self.val.fixed_scale(r)
        self.assertEqual(fixed.candidate_ids, ids)
        self.assertEqual(fixed.stage1_scores, scores[:50] + [0.6] * 20)
        self.assertEqual(r.stage1_scores[-1], 0.1)
