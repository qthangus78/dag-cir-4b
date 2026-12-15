from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
from external_cir import save_matrix
from external_judge_input import direct_request
from external_mining import combine_references, review_rows


class TestExternalReview(unittest.TestCase):
    def test_reference_pooling(self) -> None:
        queries = [{"reference_ids": list(range(n))} for n in (1, 2, 3)]
        vectors = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [-1, 0], [0, 2]], dtype=float)
        actual = combine_references(queries, vectors)
        np.testing.assert_allclose(actual, [[1, 0], [2**-.5, 2**-.5], [0, 1]])
        with self.assertRaises(ValueError):
            combine_references(queries, vectors[:-1])

    def test_6_plus_2_and_blind_controls(self) -> None:
        paths = {str(i): f"{i}.jpg" for i in range(25)}
        q = dict(query_id="q", split="val", reference_ids=["23", "21", "22"],
                 positive_ids=["20", "24"], modification_text="red")
        pool = [dict(image_id=str(i), s1_rank=i, image_path=paths[str(i)], s1_score=1/i)
                for i in range(1, 21)]
        scores = [i / 20 for i in range(1, 21)]
        _, selected, pairs = review_rows(q, pool, scores, paths)
        self.assertEqual([r["s1_rank"] for r in selected], [20, 19, 18, 17, 16, 15, 1, 2])
        self.assertTrue(selected[0]["is_official_anchor"])
        self.assertEqual(len(pairs), 9)
        self.assertEqual(pairs[-1]["candidate_id"], "24")
        self.assertNotIn("positive_ids", pairs[0])
        self.assertNotIn("rerank_score", pairs[0])
        self.assertTrue(all(not p["valid_for_submission"] and not p["train_eligible"] for p in pairs))
        request = direct_request(pairs[0], paths.__getitem__)
        images = [v["image"] for v in request.messages[0]["content"] if v["type"] == "image"]
        self.assertEqual(images, ["23.jpg", "21.jpg", "22.jpg", "20.jpg"])
        self.assertIn("image 4 satisfies", request.messages[0]["content"][-1]["text"])
        with self.assertRaises(ValueError):
            review_rows({**q, "reference_ids": ["1"]}, pool, scores, paths)

    def test_gallery_matrix_guard(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            matrix = np.eye(2, 2048, dtype=np.float32)
            save_matrix(root, "gallery", ["a", "b"], matrix)
            np.testing.assert_equal(np.load(root / "gallery.npy"), matrix)
            with self.assertRaises(ValueError):
                save_matrix(root, "gallery", ["a", "a"], matrix)
            matrix[0, 1] = np.nan
            with self.assertRaises(ValueError):
                save_matrix(root, "gallery", ["a", "b"], matrix)
