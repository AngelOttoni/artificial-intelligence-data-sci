"""Reproduce the five runs and export their artifacts."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import som

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
DATA_HASHES = {
    "exemplo_kohonen_treino.txt": "8215d6b9a3ed267afd20c62c1d992099ff2e0f779d8b9dd319daa7e9de99e1af",
    "test_data.txt": "0830d715772dbcfd7a1c0b18c19b0930602400234986393214999acf5e08ff6a",
}


def load_data(filename, count):
    """Verify the official data copy and read its four attributes."""
    path = ROOT / "data" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASHES[filename]:
        raise ValueError(f"Unexpected checksum for {path}")
    samples = np.loadtxt(path)
    if samples.shape != (count, 4) or not np.isfinite(samples).all():
        raise ValueError(f"Invalid sample matrix in {path}")
    return samples


def write_csv(path, columns, rows):
    """Write a reusable table with explicit columns."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def run_experiment(output=ROOT / "results"):
    """Train against official data, then evaluate frozen final weights."""
    from .figures import save_figures

    training = load_data("exemplo_kohonen_treino.txt", 20)
    test = load_data("test_data.txt", 5)
    for directory in ("models", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    summary, history, assignments, activations, edges = [], [], [], [], []
    test_scores, test_errors = [], []
    test_table = [[i, *sample] for i, sample in enumerate(test, 1)]
    runs = [f"T{i}" for i in range(1, len(SEEDS) + 1)]

    best_error = np.inf
    for run, seed in zip(runs, SEEDS):
        result = som.train(training, seed)
        weights = result.final_weights
        winners, errors, topology = som.assess(training, weights)
        occupied = np.bincount(winners, minlength=len(weights))
        final_error = result.quantization_history[-1]
        if final_error < best_error:
            best_error = final_error
            best_training = (run, weights, winners, result.quantization_history,
                             result.stabilization_epoch)

        np.savez(output / "models" / f"{run.lower()}.npz",
                 initial_weights=result.initial_weights, final_weights=weights,
                 neuron_ids=np.arange(1, len(weights) + 1),
                 grid_coordinates=som.COORDINATES + 1)
        epoch = result.stabilization_epoch
        summary.append((run, seed, som.EPOCHS, final_error, epoch,
                        "reached" if epoch is not None else "not_reached",
                        np.count_nonzero(occupied), np.count_nonzero(occupied == 0),
                        np.count_nonzero(result.win_counts == 0), topology))
        history.extend((run, i, error)
                       for i, error in enumerate(result.quantization_history, 1))
        assignments.extend((run, i, winner + 1, error)
                           for i, (winner, error) in enumerate(zip(winners, errors), 1))
        activations.extend((run, i, row + 1, col + 1, win_count, final_count,
                            win_count == 0, final_count == 0)
                           for i, ((row, col), win_count, final_count) in enumerate(
                               zip(som.COORDINATES, result.win_counts, occupied), 1))
        edges.extend((run, first + 1, second + 1, distance)
                     for first, second, distance in som.neighbor_distances(weights))

        test_winners, individual, test_topology = som.assess(test, weights)
        test_scores.append((run, individual.mean(), individual.var(ddof=0), test_topology))
        for i, (winner, error) in enumerate(zip(test_winners, individual)):
            test_table[i].append(winner + 1)
            test_errors.append((run, i + 1, winner + 1, error))

    tables = (
        ("training_summary", ("run_id", "seed", "epochs", "mean_quantization_error",
          "stabilization_epoch", "stabilization_status", "occupied_at_end",
          "empty_at_end", "never_won", "topographic_error"), summary),
        ("training_history", ("run_id", "epoch", "mean_quantization_error"), history),
        ("training_assignments", ("run_id", "sample_id", "neuron_id", "quantization_error"),
         assignments),
        ("neuron_activations", ("run_id", "neuron_id", "row", "column", "training_wins",
          "final_sample_count", "never_won", "empty_at_end"), activations),
        ("neighbor_distances", ("run_id", "first_neuron", "second_neuron", "distance"), edges),
        ("test_metrics", ("run_id", "mean_quantization_error", "population_variance",
          "topographic_error"), test_scores),
        ("test_errors", ("run_id", "sample_id", "neuron_id", "quantization_error"), test_errors),
        ("test_predictions", ("sample_id", "x1", "x2", "x3", "x4", *runs),
         test_table + [
             ["Erro médio de quantização", "", "", "", "", *(row[1] for row in test_scores)],
             ["Variância populacional", "", "", "", "", *(row[2] for row in test_scores)],
         ]),
    )
    for name, columns, rows in tables:
        write_csv(output / f"{name}.csv", columns, rows)

    metadata = dict(
        grid=[som.GRID_SIZE] * 2, input_dimensions=4, epochs=som.EPOCHS,
        initial_learning_rate=som.INITIAL_LEARNING_RATE, initial_sigma=som.INITIAL_SIGMA,
        learning_rate_time_constant=som.TIME_CONSTANT, sigma_time_constant=som.TIME_CONSTANT,
        seeds=SEEDS, rng="PCG64", initialization="uniform [0, 1)",
        order="fixed file order", decay_index="zero-based epoch",
        stability_tolerance=som.STABILITY_TOLERANCE, stability_window=som.STABILITY_WINDOW,
        variance_ddof=0, neuron_numbering="one-based column-major",
        adjacency="orthogonal", sha256=DATA_HASHES, best_training=best_training[0],
        python=platform.python_version(),
        packages={name: version(name) for name in ("numpy", "matplotlib")},
    )
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    save_figures(output / "figures", *best_training)
    return summary, test_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    run_experiment(parser.parse_args().output)
