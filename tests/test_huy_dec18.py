import unittest
import numpy as np
from kaggle.huy_retrieval.dec18.run import direct, metrics, retrieve, skills


class TestCirrReplay(unittest.TestCase):
    def test_known_rank(self):
        x = metrics(["a"], np.array([["wrong", "correct"]]), [{"pairid":"a", "target_hard":"correct"}])
        self.assertEqual(x["R1"], 0)
        self.assertEqual(x["R5"], 1)
        self.assertAlmostEqual(x["mAP10"], .5)
        self.assertAlmostEqual(x["Overall"], 2*.35*.7/1.05)

    def test_pool_and_ties(self):
        idx = np.arange(100)[None, :]
        pool, ret = retrieve(idx, idx, 100)
        np.testing.assert_array_equal(pool, idx[:, :50])
        np.testing.assert_array_equal(direct(pool, ret, np.ones_like(ret)), pool)
        changed = skills(pool, ret, np.arange(10)[None, :])
        np.testing.assert_array_equal(changed[:, 10:], pool[:, 10:])
        np.testing.assert_array_equal(np.sort(changed), pool)
