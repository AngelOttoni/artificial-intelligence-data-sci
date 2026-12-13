"""Run the official five RBF fits and export reusable experiment artifacts."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from . import rbf

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
DATA_HASHES = {
    "exemplo_rbf_treino.txt": "d3b34c7a221d4601b43e513a3317c3e91c7726bb47f8e2b8ffe2ffbb6682aaa4",
    "test_data.txt": "723d53aa5ad27ce17b3ddf465306bd52c0dfe5a83afd3d4331809a911bf932c5",
}


def load_data(filename, count):
    """Read and validate the exact local copy of an official dataset."""
    path = ROOT / "data" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASHES[filename]:
        raise ValueError(f"Unexpected checksum for {path}")
    samples = np.loadtxt(path)
    if samples.shape != (count, 4) or not np.isfinite(samples).all():
        raise ValueError(f"Invalid sample matrix in {path}")
    return samples


def write_csv(path, columns, rows):
    """Write a result table with explicit columns."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def run_experiment(output=ROOT / "results"):
    """Fit the five models, evaluate the official test and draw the best fit."""
    from .figures import save_figure

    train = load_data("exemplo_rbf_treino.txt", 20)
    test = load_data("test_data.txt", 5)
    inputs, targets = train[:, :3], train[:, 3]
    test_inputs, test_targets = test[:, :3], test[:, 3]
    for directory in ("models", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    summary, center_rows, training_rows, test_errors, test_scores = [], [], [], [], []
    test_table = [[i, *sample] for i, sample in enumerate(test, 1)]
    run_ids = [f"T{i}" for i in range(1, len(SEEDS) + 1)]
    models = []
    for run_id, seed in zip(run_ids, SEEDS):
        start = perf_counter()
        model = rbf.fit(inputs, targets, seed)
        seconds = perf_counter() - start
        models.append(model)

        predictions = model.predict(inputs)
        mse = np.mean((predictions - targets) ** 2)
        counts = np.bincount(model.assignments, minlength=len(model.centers))
        inertia = np.sum((inputs - model.centers[model.assignments]) ** 2)
        summary.append((run_id, seed, mse, "—", seconds, model.iterations, inertia,
                        model.sigma, model.rank,
                        model.singular_values[0] / model.singular_values[-1]))
        np.savez(output / "models" / f"{run_id.lower()}.npz",
                 initial_centers=model.initial_centers, centers=model.centers,
                 sigma=model.sigma, weights=model.weights, singular_values=model.singular_values)
        center_rows.extend((run_id, j, *center, model.sigma, weight, count)
                           for j, (center, weight, count) in enumerate(
                               zip(model.centers, model.weights, counts), 1))
        training_rows.extend((run_id, i, assignment + 1, prediction)
                             for i, (assignment, prediction) in enumerate(
                                 zip(model.assignments, predictions), 1))

        test_predictions = model.predict(test_inputs)
        percentages = 100 * np.abs((test_targets - test_predictions) / test_targets)
        test_scores.append((run_id, percentages.mean(), percentages.var(ddof=0)))
        for i, (prediction, percentage) in enumerate(zip(test_predictions, percentages)):
            test_table[i].append(prediction)
            test_errors.append((run_id, i + 1, prediction, percentage))

    best_training = min(range(len(models)), key=lambda i: summary[i][2])
    best_test = min(range(len(models)), key=lambda i: test_scores[i][1:3])
    model = models[best_training]
    x1 = np.linspace(inputs[:, 0].min(), inputs[:, 0].max(), 301)
    x2, x3 = np.median(inputs[:, 1:], axis=0)
    points = np.column_stack((x1, np.full_like(x1, x2), np.full_like(x1, x3)))
    reference = rbf.estimate_reference(points, inputs, targets)
    contributions = rbf.gaussian_matrix(points, model.centers, model.sigma) * model.weights
    curve = contributions.sum(axis=1)
    save_figure(output / "figures", run_ids[best_training], points, reference, curve, contributions)

    tables = (
        ("training_summary", ("run_id", "seed", "mse", "epochs", "training_seconds",
          "kmeans_iterations", "kmeans_inertia", "sigma", "design_rank", "design_condition"),
         summary),
        ("centers", ("run_id", "center_id", "x1", "x2", "x3", "sigma", "weight", "sample_count"),
         center_rows),
        ("training_assignments", ("run_id", "sample_id", "center_id", "prediction"), training_rows),
        ("test_metrics", ("run_id", "mape_pct", "population_variance_pct2"), test_scores),
        ("test_errors", ("run_id", "sample_id", "prediction", "absolute_percentage_error"),
         test_errors),
        ("test_predictions", ("sample_id", "x1", "x2", "x3", "target", *run_ids),
         test_table + [
             ["Erro relativo médio (%)", "", "", "", "", *(row[1] for row in test_scores)],
             ["Variância populacional (p.p.²)", "", "", "", "", *(row[2] for row in test_scores)],
         ]),
        ("slice", ("x1", "x2", "x3", "estimated_reference_idw", "rbf_prediction",
          *(f"weighted_basis_{j}" for j in range(1, rbf.CENTER_COUNT + 1))),
         [(*point, estimate, y, *basis) for point, estimate, y, basis in
          zip(points, reference, curve, contributions)]),
    )
    for name, columns, rows in tables:
        write_csv(output / f"{name}.csv", columns, rows)

    metadata = dict(
        dimensions=3, centers=rbf.CENTER_COUNT, seeds=SEEDS, rng="PCG64",
        initializer="k-means++", stop="repeated assignments",
        max_iterations=rbf.MAX_ITERATIONS, sigma="mean of ten pairwise Euclidean distances",
        output="linear, no intercept, SVD least squares",
        variance_ddof=0, sha256=DATA_HASHES, best_training=run_ids[best_training],
        best_test=run_ids[best_test], test_ordering="MAPE, population variance, run ID",
        timing="single perf_counter measurement per fit, no I/O or evaluation",
        slice=dict(variable="x1", x2=x2, x3=x3,
                   reference="inverse-distance weighting, power 2, training only"),
        python=platform.python_version(),
        packages={name: version(name) for name in ("numpy", "matplotlib")},
    )
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return summary, test_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    run_experiment(parser.parse_args().output)
