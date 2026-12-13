"""Check percentage conventions on known errors."""

import unittest

import numpy as np

from src.metrics import evaluate


class MetricTests(unittest.TestCase):
    def test_percentages(self):
        scores, signed = evaluate(np.array([2., 4.]), np.array([1., 5.]))
        np.testing.assert_equal(signed, [50., -25.])
        self.assertEqual(scores['mape_pct'], 37.5)
        self.assertEqual(scores['variance_pct2'], 156.25)
        self.assertEqual(scores['sample_variance_pct2'], 312.5)
        self.assertEqual(scores['rmse'], 1.)

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            evaluate(np.zeros(2), np.ones(2))
