"""Online Kohonen SOM and metrics for a rectangular grid."""

from dataclasses import dataclass

import numpy as np

GRID_SIZE = 3
EPOCHS = 500
INITIAL_LEARNING_RATE = 0.5
INITIAL_SIGMA = 1.5
TIME_CONSTANT = 100
STABILITY_TOLERANCE = 1e-4
STABILITY_WINDOW = 10

# Column-major numbering follows Figure 1 of the assignment.
COORDINATES = np.array([(row, col) for col in range(GRID_SIZE)
                        for row in range(GRID_SIZE)])
GRID_OFFSETS = COORDINATES[:, None] - COORDINATES[None, :]
GRID_DISTANCES_SQUARED = np.sum(GRID_OFFSETS ** 2, axis=2)
ADJACENT = GRID_DISTANCES_SQUARED == 1


@dataclass
class TrainingResult:
    """Keep the weights, post-epoch errors and online win counts."""

    initial_weights: np.ndarray
    final_weights: np.ndarray
    quantization_history: np.ndarray
    win_counts: np.ndarray
    stabilization_epoch: int | None


def assess(samples: np.ndarray, weights: np.ndarray):
    """Return winner indices, individual Euclidean errors and topographic error."""
    distances = np.linalg.norm(samples[:, None] - weights[None, :], axis=2)
    first, second = np.argsort(distances, axis=1, kind="stable")[:, :2].T
    errors = distances[np.arange(len(samples)), first]
    topographic_error = np.mean(~ADJACENT[first, second])
    return first, errors, float(topographic_error)


def stabilization_epoch(history: np.ndarray) -> int | None:
    """Return the epoch completing the first window of small changes."""
    streak = 0
    for epoch, change in enumerate(np.abs(np.diff(history)), start=2):
        streak = streak + 1 if change < STABILITY_TOLERANCE else 0
        if streak == STABILITY_WINDOW:
            return epoch
    return None


def train(samples: np.ndarray, seed: int) -> TrainingResult:
    """Train using fixed file order and one independent random initialization."""
    initial_weights = np.random.default_rng(seed).uniform(
        0.0, 1.0, (len(COORDINATES), samples.shape[1])
    )
    weights = initial_weights.copy()
    history = np.empty(EPOCHS)
    win_counts = np.zeros(len(weights), dtype=int)

    for epoch in range(EPOCHS):
        decay = np.exp(-epoch / TIME_CONSTANT)
        learning_rate = INITIAL_LEARNING_RATE * decay
        sigma = INITIAL_SIGMA * decay
        neighborhoods = np.exp(-GRID_DISTANCES_SQUARED / (2 * sigma ** 2))

        for sample in samples:
            winner = np.argmin(np.linalg.norm(weights - sample, axis=1))
            win_counts[winner] += 1
            weights += learning_rate * neighborhoods[winner, :, None] * (sample - weights)

        distances = np.linalg.norm(samples[:, None] - weights[None, :], axis=2)
        history[epoch] = distances.min(axis=1).mean()

    return TrainingResult(initial_weights, weights, history, win_counts,
                          stabilization_epoch(history))


def neighbor_distances(weights: np.ndarray):
    """Yield each orthogonal grid edge and its prototype distance once."""
    for first, second in zip(*np.nonzero(np.triu(ADJACENT))):
        distance = np.linalg.norm(weights[first] - weights[second])
        yield int(first), int(second), float(distance)
