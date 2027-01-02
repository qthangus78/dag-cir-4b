from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
from cluster_rounds import LIMIT, PLAN, TARGET, clusters, select, vote
from score_cluster_rounds import tables


def release() -> list[dict]:
    rows = [dict(query_id=f"one{n}_{k}", reference_ids=[f"p{n}"]) for n in range(200) for k in range(6)]
    rows += [dict(query_id=f"two{n}_{k}", reference_ids=[f"a{n}", f"b{n}"]) for n in range(100) for k in range(5)]
    return rows + [dict(query_id=f"shared{k}", reference_ids=["hall"]) for k in range(LIMIT + 1)]


class ClusterTests(unittest.TestCase):
    def test_report_requires_complete_original_rankings(self) -> None:
        rows = {"q1": ["photo"], "q2": ["photo"]}
        ranks = {"q1": ["x", "a"], "q2": ["s", "a"]}
        report = tables(dict(queries=rows, rankings=ranks))
        self.assertEqual(set(report), {"base", "base+vote"})
        self.assertEqual(report["base+vote"], vote(ranks, [["q1", "q2"]]))
        for bad in ({"q1": ranks["q1"]}, ranks | {"other": ["y", "a"]}):
            with self.assertRaises(ValueError):
                tables(dict(queries=rows, rankings=bad))

    def test_sample_holds_whole_clusters_and_no_widely_shared_photo(self) -> None:
        rows = release()
        ids = select(rows)
        self.assertEqual(ids, select(rows))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse([q for q in ids if q.startswith("shared")])
        chosen = set(ids)
        for members in clusters(rows).values():
            self.assertIn(len(chosen & set(members)), (0, len(members)))
        for count, prefix in ((1, "one"), (2, "two")):
            found = sum(q.startswith(prefix) for q in ids)
            self.assertTrue(TARGET[count] <= found < TARGET[count] + 6)

    def test_reference_order_separates_clusters(self) -> None:
        self.assertEqual(len(clusters([dict(query_id="x", reference_ids=["a", "b"]), dict(query_id="y", reference_ids=["b", "a"])])), 2)

    def test_vote_rewards_agreement_and_keeps_unrelated_lists(self) -> None:
        ranks = {"q1": ["x", "s", "a"], "q2": ["s", "y", "a"], "q3": ["s", "a", "z"], "other": ["m", "n", "o"], "alone": ["s", "x", "a"]}
        found = vote(ranks, [["q1", "q2", "q3", "other"], ["alone"]])
        self.assertEqual(found["q1"][0], "s")
        self.assertEqual(found["other"], ranks["other"])
        self.assertEqual(found["alone"], ranks["alone"])
        self.assertTrue(all(len(v) == len(set(v)) == 3 for v in found.values()))

    def test_plan_keeps_the_earlier_50_20_settings(self) -> None:
        self.assertEqual((PLAN["first"], PLAN["new"], PLAN["pull"], PLAN["cosine"]), (50, 20, 0.25, "original"))


if __name__ == "__main__":
    unittest.main()
