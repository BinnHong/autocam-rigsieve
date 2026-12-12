from itertools import combinations
import unittest

import numpy as np

from oracle import cover_order, exact_cover_bounds, l2_order


class OracleTest(unittest.TestCase):
    def test_l2_uses_actual_subset_max_with_negative_tokens(self):
        z = np.array([[-9., -2., -3.], [-5., -9., -1.], [-4., -3., -2.]], dtype=np.float32)
        order = l2_order(z, z.max(axis=0), len(z))
        self.assertEqual(order, [2, 0, 1])

    def test_exact_cover_bounds_contain_exhaustive_minimum_on_small_sets(self):
        rng = np.random.default_rng(42)
        for _ in range(24):
            winners = rng.integers(0, 3, (6, 10)) == 0
            winners[0] |= ~winners.any(axis=0)
            optimum = next(k for k in range(1, len(winners)+1)
                           if any(winners[list(s)].any(axis=0).all() for s in combinations(range(len(winners)), k)))
            lower, upper, chosen = exact_cover_bounds(winners)
            self.assertLessEqual(lower, optimum)
            self.assertGreaterEqual(upper, optimum)
            self.assertTrue(winners[chosen].any(axis=0).all())
            self.assertEqual(sorted(cover_order(winners)), list(range(len(winners))))

    def test_mandatory_views_prove_exact_minimum(self):
        winners = np.array([[True, False, True], [False, True, True], [False, False, True]])
        self.assertEqual(exact_cover_bounds(winners), (2, 2, [0, 1]))
