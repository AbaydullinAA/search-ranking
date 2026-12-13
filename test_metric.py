import unittest
import numpy as np
import polars as pl
from cv import info


class RankingTest(unittest.TestCase):
    def test_linear_gain_and_equal_group_weights(self):
        data = pl.DataFrame({"gid": [1, 1, 2], "target": [1, 3, 1]})
        metric = info(data)[3]
        discount = 1 / np.log2(3)
        np.testing.assert_allclose(
            metric(np.array([1.0, 1.0, 0.0])), [(1 + 3 * discount) / (3 + discount), 1]
        )
        np.testing.assert_allclose(metric(np.array([0.0, 1.0, 0.0])), [1, 1])

    def test_cutoff(self):
        metric = info(pl.DataFrame({"gid": [1] * 11, "target": [0] * 10 + [3]}))[3]
        self.assertEqual(metric(np.zeros(11))[0], 0)
