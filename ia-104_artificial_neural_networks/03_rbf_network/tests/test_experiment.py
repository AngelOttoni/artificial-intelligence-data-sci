"""Check the exported results against independent scalar calculations."""

import csv
import math
import unittest
from itertools import combinations

import numpy as np

from src import rbf
from src.experiment import ROOT, SEEDS, load_data


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = load_data("exemplo_rbf_treino.txt", 20)
        cls.test = load_data("test_data.txt", 5)
        cls.results = ROOT / "results"

    def table(self, filename):
        with (self.results / f"{filename}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_parameters_and_metrics(self):
        inputs, targets = self.training[:, :3], self.training[:, 3]
        summaries = self.table("training_summary")
        scores = self.table("test_metrics")
        predictions = self.table("test_predictions")
        for i, seed in enumerate(SEEDS, 1):
            with self.subTest(seed=seed):
                model = rbf.fit(inputs, targets, seed)
                with np.load(self.results / "models" / f"t{i}.npz") as saved:
                    for name in ("centers", "initial_centers", "weights", "singular_values"):
                        np.testing.assert_array_equal(saved[name], getattr(model, name))
                    self.assertEqual(saved["sigma"].item(), model.sigma)

                assignments = [min(range(5), key=lambda j: math.dist(x, model.centers[j]))
                               for x in inputs]
                np.testing.assert_array_equal(assignments, model.assignments)
                for j, center in enumerate(model.centers):
                    np.testing.assert_allclose(center, inputs[model.assignments == j].mean(axis=0))
                sigma = math.fsum(math.dist(a, b) for a, b in combinations(model.centers, 2)) / 10
                self.assertAlmostEqual(model.sigma, sigma)
                def basis_row(point):
                    return [math.exp(-math.dist(point, center) ** 2 / (2 * sigma ** 2))
                            for center in model.centers]
                design = np.array([basis_row(point) for point in inputs])
                residuals = design @ model.weights - targets
                np.testing.assert_allclose(design.T @ residuals, 0, atol=1e-12)
                self.assertAlmostEqual(float(summaries[i - 1]["mse"]),
                                       math.fsum(error ** 2 for error in residuals) / 20)
                relative_errors = []
                for sample, row in zip(self.test, predictions):
                    actual = math.fsum(value * weight for value, weight in
                                       zip(basis_row(sample[:3]), model.weights))
                    self.assertAlmostEqual(actual, float(row[f"T{i}"]))
                    relative_errors.append(100 * abs(actual - sample[3]) / sample[3])
                mean = math.fsum(relative_errors) / 5
                variance = math.fsum((error - mean) ** 2 for error in relative_errors) / 5
                self.assertAlmostEqual(mean, float(scores[i - 1]["mape_pct"]))
                self.assertAlmostEqual(variance, float(scores[i - 1]["population_variance_pct2"]))

    def test_slice_reference_and_weighted_sum(self):
        inputs, targets = self.training[:, :3], self.training[:, 3]
        np.testing.assert_allclose(rbf.estimate_reference(inputs, inputs, targets), targets)
        slice_rows = self.table("slice")
        for row in slice_rows:
            contribution_sum = math.fsum(float(row[f"weighted_basis_{j}"]) for j in range(1, 6))
            self.assertAlmostEqual(float(row["rbf_prediction"]), contribution_sum)
            self.assertTrue(targets.min() <= float(row["estimated_reference_idw"]) <= targets.max())
        for row in (slice_rows[0], slice_rows[-1]):
            point = [float(row[key]) for key in ("x1", "x2", "x3")]
            weights = [math.dist(point, sample) ** -2 for sample in inputs]
            expected = math.fsum(w * y for w, y in zip(weights, targets)) / math.fsum(weights)
            self.assertAlmostEqual(float(row["estimated_reference_idw"]), expected)


if __name__ == "__main__":
    unittest.main()
