"""Population moments after a fixed fraction of values is multiplied by c."""

from __future__ import annotations

import numpy as np


def population_moments(values: np.ndarray) -> tuple[float, float, float, int]:
    """Return mean, population variance, second moment, and n.

    Population variance is E[x^2] - (E[x])^2, which is the variance in the
    assignment's conversion formula. It is not the unbiased sample variance.
    """
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    n = int(array.size)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    mean = float(np.mean(array))
    second = float(np.mean(array * array))
    variance = float(second - mean * mean)
    if variance < 0 and abs(variance) < 1e-8:
        variance = 0.0
    return mean, variance, second, n


def theoretical_moments(mean: float, second: float, p: float, c: float) -> tuple[float, float, float]:
    """mean' = mean (1 - p + p c); E[x'^2] = E[x^2] (1 - p + p c^2)."""
    if not np.isfinite(mean) or not np.isfinite(second):
        return (np.nan, np.nan, np.nan)
    scale_mean = 1.0 - p + p * c
    scale_second = 1.0 - p + p * (c ** 2)
    mean_hat = float(mean * scale_mean)
    second_hat = float(second * scale_second)
    variance_hat = float(second_hat - mean_hat * mean_hat)
    if variance_hat < 0 and abs(variance_hat) < 1e-6:
        variance_hat = 0.0
    return mean_hat, variance_hat, second_hat
