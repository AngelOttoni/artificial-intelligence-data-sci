"""Run the five fixed experiments before evaluating the official test set."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate
from .mlp import forward, train

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
HASHES = {
    'training': '0ed648021f7c9bdcd8f6a87d8ba5d7e8b3772e066b59d068faef7bb654e45e96',
    'test': 'b0bfb68c640f38ada0d51eb940658b72b61a45faed285e04348d78bd978452b9'
}
SEEDS = (42, 43, 44, 45, 46)
CONFIG = dict(learning_rate=0.01, epsilon=0.01, max_epochs=10_000)


def load_data(name: str) -> np.ndarray:
    """Validate the exact local copy and its numeric schema."""
    path = ROOT / 'data' / f'{name}_data.txt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected data checksum for {name}")
    data = np.loadtxt(path)
    rows = 200 if name == 'training' else 20
    if data.shape != (rows, 4) or not np.isfinite(data).all():
        raise ValueError(f"Invalid data for {name}")
    return data


def run_training(data: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save parameters, environment, epoch histories and final metrics."""
    (RESULTS / 'models').mkdir(parents=True, exist_ok=True)
    (RESULTS / 'figures').mkdir(exist_ok=True)
    summary, records = [], []
    for number, seed in enumerate(SEEDS, 1):
        run = f'T{number}'
        params, costs, reason = train(data, seed, **CONFIG)
        np.savez(RESULTS / 'models' / f'{run.lower()}.npz', **params)
        summary.append(dict(
            run_id=run, seed=seed, initial_half_mse=costs[0],
            final_half_mse=costs[-1], final_mse=2 * costs[-1],
            epochs=len(costs) - 1, stop_reason=reason,
            converged=reason == 'target_reached'))
        for epoch, cost in enumerate(costs[1:], 1):
            records.append(dict(run_id=run, epoch=epoch, half_mse=cost,
                                mse=2 * cost))
    metadata = dict(**CONFIG, seeds=SEEDS, sha256=HASHES, rng='PCG64',
                    initialization='uniform(-0.5, 0.5)', order='fixed online',
                    criterion='post-epoch half MSE < epsilon',
                    python=platform.python_version(),
                    packages={k: version(k) for k in ('numpy', 'pandas',
                                                      'matplotlib', 'ipykernel')})
    (RESULTS / 'experiment_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    table, history = pd.DataFrame(summary), pd.DataFrame(records)
    table.to_csv(RESULTS / 'training_summary.csv', index=False)
    history.to_csv(RESULTS / 'training_history.csv', index=False)
    return table, history


def validate(test: np.ndarray, runs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict with frozen models and export the full second table."""
    table = pd.DataFrame(test, columns=['x1', 'x2', 'x3', 'target'])
    table.insert(0, 'sample_id', np.arange(1, len(test) + 1))
    scores, errors = [], []
    for run in runs:
        with np.load(RESULTS / 'models' / f'{run.lower()}.npz') as params:
            prediction = forward(test[:, :3], params)[1].ravel()
        table[run] = prediction
        metrics, signed = evaluate(test[:, 3], prediction)
        scores.append(dict(run_id=run, **metrics))
        errors.append(pd.DataFrame(dict(
            run_id=run, sample_id=table['sample_id'], signed_pct=signed,
            absolute_pct=np.abs(signed))))
    metrics = pd.DataFrame(scores).set_index('run_id')
    footer = metrics[['mape_pct', 'variance_pct2']].T
    footer.index.name = 'sample_id'
    full = pd.concat([table, footer.reset_index()], ignore_index=True)
    full.to_csv(RESULTS / 'test_predictions.csv', index=False)
    metrics.to_csv(RESULTS / 'test_metrics.csv')
    pd.concat(errors).to_csv(RESULTS / 'relative_errors.csv', index=False)
    return full, metrics
