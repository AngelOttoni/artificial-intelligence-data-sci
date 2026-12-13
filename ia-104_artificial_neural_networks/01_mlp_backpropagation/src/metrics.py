"""Relative errors in percent and absolute errors in target units."""

import numpy as np


def evaluate(target: np.ndarray, prediction: np.ndarray) -> tuple[dict, np.ndarray]:
    """Return summary statistics and signed percentage errors."""
    if target.shape != prediction.shape or np.any(target == 0):
        raise ValueError("Expected matching shapes and nonzero targets")
    error = target - prediction
    signed = 100 * error / target
    absolute = np.abs(signed)
    return {
        'mape_pct': absolute.mean(), 'variance_pct2': absolute.var(),
        'mpe_pct': signed.mean(), 'sample_variance_pct2': absolute.var(ddof=1),
        'rmse': np.sqrt(np.mean(error ** 2)), 'max_error': np.abs(error).max()
    }, signed
