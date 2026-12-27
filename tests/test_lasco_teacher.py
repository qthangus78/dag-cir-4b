from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import lasco_teacher as teacher
from cir_labels_core import rows, write_json
from lora_data import read, sha


def query(name: str, rank: int = 2, position: int = 0) -> dict:
    ids = [str(i) for i in range(50)]
    if position:
        ids[position - 1] = "t"
    return dict(query_id=name, modification_text=name, source="LaSCo", original_split="train", target_rank=rank,
                reference_ids=["r"], positive_ids=["t"], s1_ids=ids)


class TeacherTest(unittest.TestCase):
    def setUp(self) -> None:
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.cfg = dict(min_target=0.08, keep=2, max_above=4, probe=9, depth=50, round_size=10)
        self.paths = {i: i for i in ["t", "r", *map(str, range(50))]}

    def test_filters_before_expansion_and_uses_unique_pairs(self) -> None:
        pools = [query("easy", 1), query("low"), query("five"), query("four", position=1),
                 query("tie"), query("extra", position=50)]
        calls: list[list[tuple[str, str]]] = []

        def fake_score(model: object, jobs: list, cfg: dict, stats: dict) -> list[list[float]]:
            calls.append([(name, i) for _, name, ids in jobs for i in ids])
            return [[0.079 if name == "low" else 0.9 if name in ("four", "five") and i in "01234" else 0.08
                     for i in ids] for _, name, ids in jobs]

        with mock.patch.object(teacher.s1, "score_jobs", fake_score), redirect_stdout(StringIO()):
            teacher.score(pools, self.paths, None, self.cfg, self.out, {})
        self.assertEqual([len(c) for c in calls], [6, 45, 20, 20, 20, 20, 1])
        pairs = [p for c in calls for p in c]
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertEqual(calls[-1], [("tie", "49")])
        self.assertNotIn(("low", "0"), pairs)
        screened = rows(self.out / "screening.jsonl")
        self.assertEqual([q["above"] for q in screened], [0, None, 5, 4, 0, 0])
        result = rows(self.out / "teacher_scores.jsonl")
        self.assertEqual([q["query_id"] for q in result], ["four", "tie"])
        for q, pool in zip(result, pools[3:5], strict=True):
            self.assertEqual(q["candidate_ids"], list(dict.fromkeys(["t", *pool["s1_ids"]])))
            self.assertEqual(len(q["scores"]), len(q["candidate_ids"]))
        report = read(self.out / "run.json")
        self.assertTrue(report["complete"])
        self.assertEqual(report["pairs"], len(pairs))

    def test_keeps_thresholds_on_shortfall_and_target_at_end(self) -> None:
        class Equal:
            def score_candidates(self, refs: list[str], text: str, candidates: list[str]) -> object:
                import numpy as np
                return np.ones(len(candidates))

        with redirect_stdout(StringIO()):
            teacher.score([query("only", 1, 50)], self.paths, Equal(), self.cfg, self.out, {})
        report = read(self.out / "run.json")
        self.assertEqual((report["complete"], report["shortfall"], report["pairs"]), (False, 1, 50))

    def test_no_survivor_or_bad_score(self) -> None:
        with mock.patch.object(teacher.s1, "score_jobs", return_value=[[0.01]]) as score, redirect_stdout(StringIO()):
            teacher.score([query("low")], self.paths, None, self.cfg, self.out, {})
        self.assertEqual(score.call_count, 1)
        self.assertEqual(rows(self.out / "teacher_scores.jsonl"), [])
        with mock.patch.object(teacher.s1, "score_jobs", return_value=[[float("nan")]]), self.assertRaises(ValueError):
            teacher.score([query("bad")], self.paths, None, self.cfg, self.out, {})

    def test_frozen_roster_checks_and_registry(self) -> None:
        from src.data.schemas import PinPointTrainingViolationError

        train, evaluation = self.out / "train", self.out / "eval"
        evaluation.mkdir()
        queries, gallery = train / "lasco_queries.json", train / "lasco_gallery.json"
        write_json(queries, [query("train")])
        write_json(gallery, ["r", "t"])
        cfg = dict(queries=1, gallery=2, inputs_sha256={p.name: sha(p) for p in (queries, gallery)})
        with mock.patch.dict(os.environ, CS419_EVAL_REGISTRY=str(self.out / "registry.json")):
            teacher.Guard.register_eval_only(evaluation, ["t"])
            with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(PinPointTrainingViolationError, "shares 1"):
                teacher.load_selection(train, cfg)
            write_json(gallery, ["r", "x"])
            with self.assertRaisesRegex(ValueError, "Quick Save"):
                teacher.load_selection(train, cfg)


if __name__ == "__main__":
    unittest.main()
