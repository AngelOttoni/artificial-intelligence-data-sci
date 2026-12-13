"""Fit a Gaussian radial basis network with k-means and least squares."""

from dataclasses import dataclass

import numpy as np

CENTER_COUNT = 5
MAX_ITERATIONS = 100


@dataclass
class RBFModel:
    """Store the hidden layer and the fitted linear output."""

    centers: np.ndarray
    sigma: float
    weights: np.ndarray
    initial_centers: np.ndarray
    assignments: np.ndarray
    iterations: int
    rank: int
    singular_values: np.ndarray

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Evaluate the fitted linear output."""
        return gaussian_matrix(inputs, self.centers, self.sigma) @ self.weights


def squared_distances(inputs, centers):
    """Return squared Euclidean distances between all input-center pairs."""
    differences = inputs[:, None, :] - centers[None, :, :]
    return np.sum(differences ** 2, axis=2)


def initialize_centers(inputs, rng):
    """Select five input vectors by k-means++ sampling."""
    centers = [inputs[rng.integers(len(inputs))]]
    for _ in range(1, CENTER_COUNT):
        nearest = squared_distances(inputs, np.asarray(centers)).min(axis=1)
        centers.append(inputs[rng.choice(len(inputs), p=nearest / nearest.sum())])
    return np.asarray(centers)


def fit_centers(inputs, initial_centers):
    """Repeat Lloyd updates until assignments repeat or the limit is reached."""
    centers = initial_centers.copy()
    previous = None
    for iteration in range(1, MAX_ITERATIONS + 1):
        distances = squared_distances(inputs, centers)
        assignments = distances.argmin(axis=1)
        counts = np.bincount(assignments, minlength=len(centers))
        # Move the worst-represented points from clusters that can spare them.
        for empty in np.flatnonzero(counts == 0):
            residuals = distances[np.arange(len(inputs)), assignments]
            donor = np.where(counts[assignments] > 1, residuals, -np.inf).argmax()
            counts[assignments[donor]] -= 1
            assignments[donor] = empty
            counts[empty] += 1
        if np.array_equal(assignments, previous):
            return centers, assignments, iteration
        centers = np.stack([inputs[assignments == j].mean(axis=0)
                            for j in range(len(centers))])
        previous = assignments
    raise RuntimeError("K-means did not converge within the iteration limit")


def gaussian_matrix(inputs, centers, sigma):
    """Evaluate each Gaussian for every input vector."""
    return np.exp(-squared_distances(inputs, centers) / (2 * sigma ** 2))


def fit(inputs, targets, seed):
    """Fit centers, a shared width and an output without an intercept."""
    if len(np.unique(inputs, axis=0)) < CENTER_COUNT:
        raise ValueError("At least five distinct inputs are required")
    initial = initialize_centers(inputs, np.random.default_rng(seed))
    centers, assignments, iterations = fit_centers(inputs, initial)
    first, second = np.triu_indices(len(centers), k=1)
    sigma = float(np.linalg.norm(centers[first] - centers[second], axis=1).mean())
    design = gaussian_matrix(inputs, centers, sigma)
    weights, _, rank, values = np.linalg.lstsq(design, targets, rcond=None)
    return RBFModel(centers, sigma, weights, initial, assignments, iterations, rank, values)


def estimate_reference(points, inputs, targets):
    """Estimate a reference by inverse squared distance in the 3D input space."""
    distances = squared_distances(points, inputs)
    exact = distances == 0
    nearest = distances.min(axis=1, keepdims=True)
    weights = np.divide(nearest, distances, out=np.zeros_like(distances), where=distances > 0)
    weights[exact.any(axis=1)] = exact[exact.any(axis=1)]
    return (weights @ targets) / weights.sum(axis=1)
