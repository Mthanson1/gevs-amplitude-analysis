"""
Statistical helpers used throughout the report: Chebyshev's inequality,
Gaussian two-sided tail probability, and the Wilson score interval for a
binomial proportion.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats


def chebyshev_bound(k: float) -> float:
    """
    Distribution-agnostic upper bound on P(|X - mu| >= k*sigma), via
    Chebyshev's inequality: P(|X - mu| >= a) <= sigma^2 / a^2, with
    a = k*sigma so the bound simplifies to 1/k^2.
    """
    return 1.0 / k**2


def gaussian_two_sided_tail(k: float) -> float:
    """
    Exact two-sided tail probability P(|Z| >= k) for a standard normal Z,
    equivalently P(|X - mu| >= k*sigma) for X ~ N(mu, sigma^2).
    """
    return float(2 * (1 - sp_stats.norm.cdf(k)))


def wilson_interval(k_successes: int, n_trials: int, confidence: float = 0.95) -> dict:
    """
    Wilson score confidence interval for a binomial proportion. Preferred
    over the normal approximation when the observed proportion is near 0
    or 1 or when n is not large relative to the rarity of the event, both
    of which apply to the rare-exceedance counts in this report.

    Returns a dict with p_hat, p_wilson, half_width, and the interval
    bounds (lower, upper).
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")

    z = sp_stats.norm.ppf(0.5 + confidence / 2)
    p_hat = k_successes / n_trials

    denom = 1 + z**2 / n_trials
    center = (p_hat + z**2 / (2 * n_trials)) / denom
    half_width = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n_trials + z**2 / (4 * n_trials**2))

    return {
        "p_hat": p_hat,
        "p_wilson": center,
        "half_width": half_width,
        "lower": center - half_width,
        "upper": center + half_width,
        "z": z,
    }


def normal_ci_mean(sample: np.ndarray, confidence: float = 0.95) -> dict:
    """
    Standard 95%-style CI of the mean via the normal approximation:
    mean +/- z * s / sqrt(n). Used for the exceedance-probability
    sampling distribution across Monte Carlo realizations.
    """
    sample = np.asarray(sample, dtype=float)
    n = len(sample)
    mean = sample.mean()
    std = sample.std(ddof=1)
    z = sp_stats.norm.ppf(0.5 + confidence / 2)
    se = std / np.sqrt(n)
    return {
        "mean": mean,
        "std": std,
        "se": se,
        "z": z,
        "lower": mean - z * se,
        "upper": mean + z * se,
    }
