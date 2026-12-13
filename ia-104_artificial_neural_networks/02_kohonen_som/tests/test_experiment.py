"""Verify the vectorized SOM against a scalar reference and exported results."""

import csv
import math
import unittest

import numpy as np

from src import som
from src.experiment import ROOT, SEEDS, load_data


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = load_data("exemplo_kohonen_treino.txt", 20)
        cls.test = load_data("test_data.txt", 5)
        cls.results = ROOT / "results"

    def read_table(self, name):
        with (self.results / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_stabilization_has_ten_strict_post_epoch_differences(self):
        self.assertIsNone(som.stabilization_epoch(np.zeros(10)))
        self.assertEqual(som.stabilization_epoch(np.zeros(11)), 11)
        self.assertEqual(som.stabilization_epoch(np.r_[1e-4, np.zeros(11)]), 12)

    def test_scalar_reference_and_reproducible_weights(self):
        coordinates = [(i % 3, i // 3) for i in range(9)]
        reference_samples = self.training.tolist()
        for i, seed in enumerate(SEEDS, 1):
            with self.subTest(seed=seed):
                run = som.train(self.training, seed)
                with np.load(self.results / "models" / f"t{i}.npz") as saved:
                    np.testing.assert_array_equal(run.initial_weights, saved["initial_weights"])
                    np.testing.assert_array_equal(run.final_weights, saved["final_weights"])
                    np.testing.assert_array_equal(saved["grid_coordinates"], np.array(coordinates) + 1)

                weights = run.initial_weights.tolist()
                expected_history = []
                wins = [0] * 9
                for epoch in range(500):
                    decay = math.exp(-epoch / 100)
                    eta, sigma = 0.5 * decay, 1.5 * decay
                    for sample in reference_samples:
                        winner = min(range(9), key=lambda neuron: math.dist(weights[neuron], sample))
                        wins[winner] += 1
                        for j, weight in enumerate(weights):
                            grid_distance = math.dist(coordinates[winner], coordinates[j])
                            gain = eta * math.exp(-(grid_distance ** 2) / (2 * sigma ** 2))
                            for k, feature in enumerate(sample):
                                weight[k] += gain * (feature - weight[k])
                    expected_history.append(math.fsum(
                        min(math.dist(weight, sample) for weight in weights)
                        for sample in reference_samples
                    ) / 20)
                np.testing.assert_allclose(weights, run.final_weights, rtol=0, atol=1e-14)
                np.testing.assert_allclose(expected_history, run.quantization_history,
                                           rtol=0, atol=1e-14)
                np.testing.assert_array_equal(wins, run.win_counts)
                changes = np.abs(np.diff(expected_history))
                matches = [end + 1 for end in range(10, len(expected_history))
                           if max(changes[end - 10:end]) < 1e-4]
                self.assertEqual(run.stabilization_epoch, next(iter(matches), None))

    def test_exports_match_frozen_weights(self):
        scores = self.read_table("test_metrics")
        predictions = self.read_table("test_predictions")
        errors = self.read_table("test_errors")
        history = self.read_table("training_history")
        runs = self.read_table("training_summary")
        activations = self.read_table("neuron_activations")
        assignments = self.read_table("training_assignments")
        for number, seed in enumerate(SEEDS, 1):
            run_id = f"T{number}"
            with self.subTest(run=run_id):
                result = som.train(self.training, seed)
                saved_weights = result.final_weights.copy()
                train_winners, train_errors, _ = som.assess(self.training, saved_weights)
                winner_ids, expected_errors = [], []
                for sample in self.test:
                    pairs = [(math.dist(weight, sample), j)
                             for j, weight in enumerate(saved_weights, 1)]
                    error, winner = min(pairs)
                    winner_ids.append(winner)
                    expected_errors.append(error)
                mean = math.fsum(expected_errors) / 5
                variance = math.fsum((error - mean) ** 2 for error in expected_errors) / 5
                test_score = scores[number - 1]
                self.assertAlmostEqual(float(test_score["mean_quantization_error"]), mean)
                self.assertAlmostEqual(float(test_score["population_variance"]), variance)
                for i, (winner, error) in enumerate(zip(winner_ids, expected_errors)):
                    self.assertEqual(int(predictions[i][run_id]), winner)
                    individual = errors[(number - 1) * 5 + i]
                    self.assertEqual(int(individual["neuron_id"]), winner)
                    self.assertAlmostEqual(float(individual["quantization_error"]), error)
                np.testing.assert_array_equal(saved_weights, result.final_weights)

                saved_history = [float(row["mean_quantization_error"])
                                 for row in history if row["run_id"] == run_id]
                np.testing.assert_array_equal(saved_history, result.quantization_history)
                self.assertAlmostEqual(float(runs[number - 1]["mean_quantization_error"]),
                                       train_errors.mean())
                saved_activations = [row for row in activations if row["run_id"] == run_id]
                self.assertEqual(sum(int(row["training_wins"]) for row in saved_activations),
                                 500 * len(self.training))
                np.testing.assert_array_equal([int(row["training_wins"]) for row in saved_activations],
                                              result.win_counts)
                np.testing.assert_array_equal([int(row["neuron_id"]) for row in assignments
                                               if row["run_id"] == run_id], train_winners + 1)


if __name__ == "__main__":
    unittest.main()
