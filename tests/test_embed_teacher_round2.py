from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import cir_s1_mining as s1
from embed_teacher_round2 import (
    BASE, FAR, FILL, NEAR, PACKS, STATUS, check_manifest, choose_queries, find_inputs, plan, previous_rows, rank_gallery,
)


def query(query_id: str, source: str = "MERIT", **change) -> dict:
    return {"query_id": query_id, "source": source, "split": "train", "modification_text": "text", "reference_ids": ["r"],
            "positive_ids": ["t"], "released_ids": [], "scored_ids": [], **change}


class PlanTest(unittest.TestCase):
    def test_missing_labels_come_first_and_nothing_is_scored_twice(self) -> None:
        q = query("q", released_ids=["n1", "n2"], scored_ids=["n2", "c1"])
        ranks = {"q": {"nearest": ["r", "t", "c1", "n1", "c2", "c3", "c4", "c5"]}}
        jobs = plan([q], ranks, near=3, far=5)
        # The reference and the target are not candidates. c5 is the sixth photo.
        self.assertEqual([(phase, ids) for phase, _, ids in jobs], [(FILL, ["t", "n1"]), (NEAR, ["c2"]), (FAR, ["c3", "c4"])])

    def test_phases_keep_their_order_across_queries(self) -> None:
        rows = [query(str(n)) for n in range(20)]
        ranks = {str(n): {"nearest": [f"a{k}" for k in range(5)]} for n in range(20)}
        phases = [phase for phase, _, _ in plan(rows, ranks, near=3, far=5)]
        self.assertEqual(phases, sorted(phases))
        self.assertEqual(phases.count(FAR), 20)

    def test_cirr_queries_solved_by_the_sentence_are_left_out(self) -> None:
        rows = [query("m"), query("easy", "CIRR", scored_ids=["t"]), query("unscored", "CIRR"), query("good", "CIRR", scored_ids=["t"])]
        ranks = {"m": {"text_rank": 1}, "easy": {"text_rank": 10}, "unscored": {"text_rank": 11}, "good": {"text_rank": 50}}
        self.assertEqual([q["query_id"] for q in choose_queries(rows, ranks, 1, 10)], ["m", "good"])
        self.assertEqual([q["query_id"] for q in choose_queries(rows, ranks, 9, 10)], ["m", "good", "unscored"])


class RankTest(unittest.TestCase):
    def test_rank_ignores_references_and_uses_the_best_target(self) -> None:
        gallery = np.eye(4, dtype=np.float32)
        joint = np.array([[0.9, 0.5, 0.7, 0.1]], dtype=np.float32)
        text = np.array([[0.0, 0.1, 0.8, 0.9]], dtype=np.float32)
        q = query("q", reference_ids=["a", "outside"], positive_ids=["b", "d"])
        ranks, nearest = rank_gallery(joint, text, gallery, ["a", "b", "c", "d"], [q], "cpu")
        self.assertEqual((ranks["q"]["target_rank"], ranks["q"]["text_rank"]), (2, 1))
        self.assertEqual(ranks["q"]["nearest"], ["c", "b", "d"])
        self.assertEqual(nearest[0, :4].tolist(), [2, 1, 3, -1])


class PackTest(unittest.TestCase):
    def manifest(self, **change) -> dict:
        return {"queries": [query("q", **change)], "gallery_ids": ["t"],
                "files": {"t": ["base", "CIRR/t.png"], "r": ["round1", "images/r.jpg"]}}

    def test_only_complete_train_packs_pass(self) -> None:
        check_manifest(self.manifest(), 1)
        for change in ({"split": "val"}, {"modification_text": ""}, {"positive_ids": ["r"]}, {"released_ids": ["lost"]}):
            with self.assertRaises(ValueError):
                check_manifest(self.manifest(**change), 1)
        escaped = self.manifest()
        escaped["files"]["t"] = ["base", "../secret.png"]
        with self.assertRaises(ValueError):
            check_manifest(escaped, 1)

    def test_inputs_are_found_once(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (f"v4/data/{BASE}", "m/shared_qwen_inputs", "t/cirr_mining_inputs/wheels", "p"):
                (root / name).mkdir(parents=True)
            (root / "m/shared_qwen_inputs/manifest.json").write_text("{}")
            (root / "t/cirr_mining_inputs/model_manifest.json").write_text(json.dumps({"model": s1.RERANKER_MODEL}))
            for name in PACKS.values():
                (root / "p" / name).touch()
            with self.assertRaises(RuntimeError):
                find_inputs(root, "new.bin")
            (root / "p/new.bin").touch()
            found = find_inputs(root, "new.bin")
            self.assertEqual(found["base"], root / "v4/data" / BASE)
            self.assertEqual((found["manifest"], found["previous"]), (root / "p/new.bin", []))

    def test_only_rows_of_the_same_pack_are_reused(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / STATUS
            path.write_text(json.dumps({"archive_sha256": "x", "pairs": 1, "fallback_mode": False}))
            (Path(folder) / "round2_scores.jsonl").write_text('{"query_id": "q"}\n{"query_')
            self.assertEqual(previous_rows([path], "x"), [{"query_id": "q"}])
            self.assertEqual(previous_rows([path], "y"), [])


if __name__ == "__main__":
    unittest.main()
