from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from lora_data import save, sha
import wemm_lasco as lasco


def row(qid: int, reference: int, target: int, text: str = "") -> dict:
    return {"qid": qid, "query-image": [reference, ""], "target-image": [target, ""], "query-text": text or f"make it number {qid}"}


class PoolTest(unittest.TestCase):
    def test_drops_validation_photos_questions_short_and_repeated_rows(self) -> None:
        good = [row(1, 1, 2), row(2, 3, 4)]
        bad = [row(3, 9, 5), row(4, 5, 9), row(5, 6, 7, "is the dog now brown?"), row(6, 6, 7, "a red dog"), row(7, 8, 8)]
        pool = lasco.pick_pool(good + bad, {lasco.photo_id(9)}, 4, 2)
        self.assertEqual({q["query_id"] for q in pool}, {"lasco:train:1", "lasco:train:2"})
        with self.assertRaises(ValueError):
            lasco.pick_pool(good + bad, {lasco.photo_id(9)}, 4, 3)
        for twin in (row(8, 1, 6), row(8, 6, 2), row(8, 6, 7, "Make it number 1.")):   # same reference, target or sentence
            with self.assertRaises(ValueError):
                lasco.pick_pool([good[0], twin], set(), 4, 2)

    def test_order_does_not_depend_on_the_file(self) -> None:
        rows = [row(n, n, n + 100) for n in range(30)]
        self.assertEqual(lasco.pick_pool(rows, set(), 4, 10), lasco.pick_pool(rows[::-1], set(), 4, 10))


class CollectTest(unittest.TestCase):
    ranked = np.array([[5, 6, 7], [5, 8, 9]])

    def test_takes_required_photos_then_one_rank_at_a_time(self) -> None:
        self.assertEqual(lasco.collect([1, 2, 1], self.ranked, 5), ([1, 2, 5, 6, 8], 3))
        self.assertEqual(lasco.collect([1], self.ranked, 3), ([1, 5, 6], 2))

    def test_small_lists_and_too_many_required_photos(self) -> None:
        self.assertEqual(lasco.collect([1], np.array([[2, -1]]), 9), ([1, 2], 2))
        with self.assertRaises(ValueError):
            lasco.collect([1, 2, 3], self.ranked, 2)


class MissingTest(unittest.TestCase):
    query = {"teacher_ids": ["t", "a"], "reference_ids": ["r"], "positive_ids": ["t"], "target_copy_ids": ["c"]}

    def test_adds_only_unscored_photos_up_to_the_limit(self) -> None:
        near = ["r", "t", "a", "c", "x", "y", "z"]
        self.assertEqual(lasco.missing_photos(self.query, near, 4), ["x", "y"])
        self.assertEqual(lasco.missing_photos(self.query, near, 1), [])


class PhotoTest(unittest.TestCase):
    def test_validation_photos_are_left_out(self) -> None:
        with TemporaryDirectory() as folder:
            staged = Path(folder) / "staged"
            staged.mkdir()
            with ZipFile(staged / lasco.PHOTOS, "w") as archive:
                for n in (1, 2, 3):
                    archive.writestr(f"train2014/COCO_train2014_{n:012d}.jpg", b"x")
            save(staged / lasco.POOL, [])
            save(staged / lasco.SUMMARY, {"photos": 3, "photos_bytes": (staged / lasco.PHOTOS).stat().st_size, "pool_sha256": sha(staged / lasco.POOL),
                                          "banned": [2]})
            photos = lasco.coco_photos(staged, Path(folder) / "scratch")
            self.assertEqual(list(photos), [lasco.photo_id(1), lasco.photo_id(3)])
            self.assertTrue(all(Path(p).is_file() for p in photos.values()))


class RunTest(unittest.TestCase):
    """The whole GPU stage on toy vectors: photo n points along axis n."""

    def test_selects_queries_photos_and_missing_merit_scores(self) -> None:
        import embed_lora
        import wemm_data
        import wemm_trial

        size = 12
        eye = np.eye(size, dtype=np.float32)
        coco = {lasco.photo_id(n): f"{n}" for n in range(size)}
        ids = [f"m{n}" for n in range(size)]
        merit_paths = {i: str(n) for n, i in enumerate(ids)}
        merit = [{"query_id": "merit:1", "source": "MERIT", "reference_ids": ["m0"], "positive_ids": ["m1"], "modification_text": "1",
                  "teacher_ids": ["m1", "m2"]},
                 {"query_id": "merit:2", "source": "MERIT", "reference_ids": ["m0"], "positive_ids": ["m1"], "modification_text": "1",
                  "teacher_ids": ids[1:6]}]
        # The sentence names the axis it points to. Query 0 is solved by its sentence, the others need the photo.
        pool = [{"query_id": f"lasco:train:{n}", "source": "LaSCo", "reference_ids": [lasco.photo_id(n)], "positive_ids": [lasco.photo_id(n + 5)],
                 "modification_text": str(5 if n == 0 else 11)} for n in range(3)]

        class Backbone:
            instruction = ""

            def __init__(self, folder: Path, cfg: dict) -> None:
                pass

            def encode_images(self, paths: list[str], batch: int) -> np.ndarray:
                return eye[[int(p) for p in paths]]

            def encode_queries(self, queries: list, batch: int) -> np.ndarray:
                return np.stack([eye[int(text)] + sum((0.5 * eye[int(p) + 5] for p in paths), 0 * eye[0]) for paths, text in queries])

        cfg = {"wording": "w", "solved_by_text": 1, "batch": 2, "merit": {"scored": 4}, "lasco": {"queries": 2, "gallery": 6}}
        embedder = {"name": "n", "revision": "r", "sha256": {}, "query_instructions": {"w": ""}, "card": {}, "device": "cpu"}
        with TemporaryDirectory() as folder:
            work = Path(folder)
            save(work / lasco.POOL, pool)
            with (mock.patch.object(embed_lora, "load_pack", return_value=(merit, None, ids, merit_paths)),
                  mock.patch.object(lasco, "coco_photos", return_value=coco), mock.patch.object(wemm_trial, "WeMMBackbone", Backbone),
                  mock.patch.object(wemm_trial, "check_card", return_value=[]), mock.patch.object(wemm_data, "check_release"),
                  redirect_stdout(StringIO())):
                report = lasco.run({"lasco": work, "pack": work}, "", work, embedder, cfg, work / "scratch", work / "out", 0.0, {})
            extra = lasco.read(work / "out/merit_extra.json")
            self.assertEqual([r["query_id"] for r in extra], ["merit:1"])           # the other one already has enough scores
            self.assertEqual(len(extra[0]["new_ids"]), 2)
            self.assertEqual(extra[0]["new_ids"][0], "m5")                          # what the reference photo points to
            self.assertFalse({"m0", "m1", "m2"} & set(extra[0]["new_ids"]))
            queries = lasco.read(work / "out/lasco_queries.json")
            self.assertEqual([q["query_id"] for q in queries], ["lasco:train:1", "lasco:train:2"])
            gallery = lasco.read(work / "out/lasco_gallery.json")
            self.assertEqual(len(gallery), 6)
            self.assertLessEqual({i for q in queries for i in q["reference_ids"] + q["positive_ids"]}, set(gallery))
            self.assertIn(lasco.photo_id(11), gallery)                              # rank 1 of both queries
            self.assertEqual((report["solved_by_text"], report["complete"], report["merit_new_pairs"]), (1, True, 2))


if __name__ == "__main__":
    unittest.main()
