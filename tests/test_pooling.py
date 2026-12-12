import unittest

import torch

from pooling import pool_views


class PoolingTest(unittest.TestCase):
    def setUp(self):
        self.tokens = torch.tensor([[[-5., -2.]], [[-3., -2.]], [[10., 20.]]])

    def test_negative_ties_permutation_and_invalid_padding(self):
        expected = torch.tensor([[[-3., -2.]]])
        for ids in (None, (1, 0)):
            torch.testing.assert_close(pool_views(self.tokens, ids, valid=[True, True, False], groups=[2, 1]), expected)
        torch.testing.assert_close(pool_views(self.tokens, [0]), self.tokens[:1])

    def test_reject_invalid_selections(self):
        for options in ({'indices': []}, {'indices': [0, 0]}, {'indices': [-1]},
                        {'indices': [2], 'valid': [True, True, False]}, {'valid': [False]*3}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                pool_views(self.tokens, **options)

    def test_reject_active_nan(self):
        self.tokens[2] = torch.nan
        with self.assertRaises(ValueError):
            pool_views(self.tokens)
        self.assertTrue(torch.isfinite(pool_views(self.tokens, valid=[True, True, False])).all())

    def test_reject_bad_grouping(self):
        for groups in ([1, 1], [3, 0], [], [4, -1]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                pool_views(self.tokens, groups=groups)
