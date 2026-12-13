"""Audit exported results against fresh independent training runs."""

import statistics
import unittest

import numpy as np
import pandas as pd

from src.experiment import CONFIG, RESULTS, SEEDS, load_data
from src.mlp import forward, initialize, train


class ExperimentTests(unittest.TestCase):
    def test_data(self):
        inputs = []
        for name in ('training', 'test'):
            data = load_data(name)
            self.assertTrue(((data >= 0) & (data <= 1)).all())
            inputs.extend(map(tuple, data[:, :3]))
        self.assertEqual(len(set(inputs)), 220)

    def test_reproduction(self):
        data, test = load_data('training'), load_data('test')
        summary = pd.read_csv(RESULTS / 'training_summary.csv')
        history = pd.read_csv(RESULTS / 'training_history.csv')
        table = pd.read_csv(RESULTS / 'test_predictions.csv')
        scores = pd.read_csv(RESULTS / 'test_metrics.csv', index_col=0)
        self.assertEqual(table.shape, (22, 10))
        np.testing.assert_allclose(table.iloc[:20, 1:5], test)
        self.assertEqual(summary.seed.tolist(), list(SEEDS))
        self.assertEqual(len({initialize(s)['w1'].tobytes() for s in SEEDS}), 5)
        for row in summary.itertuples():
            run = row.run_id
            p, costs, reason = train(data, row.seed, **CONFIG)
            self.assertEqual(reason, row.stop_reason)
            self.assertEqual(len(costs) - 1, row.epochs)
            self.assertGreaterEqual(min(costs[1:-1]), CONFIG['epsilon'])
            self.assertLess(costs[-1], CONFIG['epsilon'])
            self.assertAlmostEqual(costs[-1], row.final_half_mse)
            self.assertAlmostEqual(2 * costs[-1], row.final_mse)
            np.testing.assert_allclose(
                history.loc[history.run_id == run, 'half_mse'], costs[1:])
            with np.load(RESULTS / 'models' / f'{run.lower()}.npz') as saved:
                for key in p:
                    np.testing.assert_allclose(p[key], saved[key])
            pred = forward(test[:, :3], p)[1].ravel()
            np.testing.assert_allclose(pred, table[run][:20])
            errors = [100 * abs(1 - y / d) for y, d in zip(pred, test[:, 3])]
            expected = [statistics.mean(errors), statistics.pvariance(errors)]
            np.testing.assert_allclose(table[run].tail(2), expected)
            np.testing.assert_allclose(scores.loc[run].iloc[:2], expected)
