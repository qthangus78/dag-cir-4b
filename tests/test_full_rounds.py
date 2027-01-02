from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
from cluster_rounds import LIMIT, clusters, select
from full_rounds import PARTS, PLAN, missing, split, voted
from join_full_rounds import joined
from score_full_rounds import RUNS


def release() -> list[dict]:
    rows = [dict(query_id=f"one{n}_{k}", reference_ids=[f"p{n}"]) for n in range(200) for k in range(6)]
    rows += [dict(query_id=f"two{n}_{k}", reference_ids=[f"a{n}", f"b{n}"]) for n in range(100) for k in range(5)]
    return rows + [dict(query_id=f"shared{k}", reference_ids=["hall"]) for k in range(LIMIT + 1)]


class FullRoundsTests(unittest.TestCase):
    def test_only_queries_without_a_ranking_are_left(self) -> None:
        rows = release()
        left = missing(rows, ["one0_0", "two0_0"])
        done = {"one0_0", "two0_0", *select(rows)} | {r["query_id"] for r in rows if r["query_id"].startswith("shared")}
        self.assertEqual(set(left), {r["query_id"] for r in rows} - done)
        self.assertEqual(len(left), len(set(left)))

    def test_parts_cover_every_query_once_and_keep_clusters_whole(self) -> None:
        rows = release()
        left = missing(rows, [])
        parts = [split(rows, left, n) for n in range(1, PARTS + 1)]
        self.assertEqual(sorted(q for p in parts for q in p), sorted(left))
        self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 6)
        for members in clusters(rows).values():
            self.assertLessEqual(sum(bool(set(members) & set(p)) for p in parts), 1)

    def test_vote_leaves_widely_shared_photos_alone(self) -> None:
        rows = [dict(query_id=f"s{k}", reference_ids=["hall"]) for k in range(LIMIT + 1)]
        rows += [dict(query_id=q, reference_ids=["p"]) for q in ("q1", "q2", "q3")]
        ranks = {f"s{k}": ["x", "y", "z"] if k else ["y", "z", "x"] for k in range(LIMIT + 1)}
        ranks |= {"q1": ["x", "s", "a"], "q2": ["s", "x", "a"], "q3": ["s", "a", "x"]}
        found = voted(ranks, rows)
        self.assertEqual(found["s0"], ["y", "z", "x"])
        self.assertEqual(found["q1"][0], "s")
        self.assertEqual(list(found), list(ranks))

    def test_join_rejects_gaps_repeats_and_reference_photos(self) -> None:
        rows = [dict(query_id="q1", reference_ids=["r"]), dict(query_id="q2", reference_ids=["r"])]
        good = [f"i{n}" for n in range(50)]
        newer = good[::-1]
        self.assertEqual(joined(rows, [{"q2": good, "q1": good}, {"q1": newer}]), {"q1": newer, "q2": good})
        for bad in ({"q1": good}, {"q1": good, "q2": good[:49]}, {"q1": good, "q2": good[:49] + ["i0"]}, {"q1": good, "q2": good[:49] + ["r"]}):
            with self.assertRaises(ValueError):
                joined(rows, [bad])

    def test_only_base_and_voting_are_scored(self) -> None:
        self.assertEqual(RUNS, ("plain", "vote_NEEDS_TA"))

    def test_plan_keeps_the_earlier_50_20_settings(self) -> None:
        self.assertEqual((PLAN["first"], PLAN["new"], PLAN["pull"], PLAN["top"], PLAN["min_p"], PLAN["cosine"]), (50, 20, 0.25, 10, 0.5, "original"))


if __name__ == "__main__":
    unittest.main()
