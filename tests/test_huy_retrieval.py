from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from kaggle.huy_retrieval.replay import fuse, load_orders, vote


class HuyRetrievalTest(unittest.TestCase):
    def test_pool_votes_and_penalty(self) -> None:
        self.assertEqual(vote([2, 3]), {2: 1 / 11, 3: 1 / 12})
        similarity = np.zeros((5, 5))
        # Candidate 4 contributes votes only. Candidate 3 wins on the BGE score.
        args = (0, [1, 2], [4, 3], [3, 2], [1., 0.], [4, 3])
        self.assertEqual(fuse(*args, similarity), [3, 1, 2])
        similarity[1:3, 3] = 1
        self.assertEqual(fuse(*args, similarity), [1, 2, 3])

    def test_reference_exclusion(self) -> None:
        with self.assertRaisesRegex(ValueError, "Reference"):
            fuse(0, [0], [2], [1, 2], [1., 0.], [2], np.eye(3))

    def test_join_by_id_and_validate_gallery(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.npz"
            ids = [str(i) for i in range(100)]
            np.savez(path, ids=ids, query_ids=["b", "a"], v2=[np.arange(100), np.arange(99, -1, -1)])
            self.assertEqual(load_orders(path, "v2", ids, {"a", "b"})["a"][0], 99)
            with self.assertRaisesRegex(ValueError, "gallery"):
                load_orders(path, "v2", ids[::-1], {"a", "b"})
            with self.assertRaisesRegex(ValueError, "query"):
                load_orders(path, "v2", ids, {"a", "c"})
            np.savez(path, ids=ids, query_ids=["a"], v2=[np.zeros(100, dtype=int)])
            with self.assertRaisesRegex(ValueError, "duplicate candidate"):
                load_orders(path, "v2", ids, {"a"})
