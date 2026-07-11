"""
Verification helpers for a synthesized waveform: Welch's method PSD
re-estimation and an R^2 goodness-of-fit against the input PSD.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch


def welch_psd(signal: np.ndarray, fs: float, nperseg: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the single-sided PSD of `signal` via Welch's method."""
    freqs, psd_est = welch(signal, fs=fs, nperseg=nperseg)
    return freqs, psd_est


def psd_r_squared(psd_input: np.ndarray, psd_estimated: np.ndarray) -> float:
    """
    R^2 goodness-of-fit between an input PSD and a re-estimated PSD
    (e.g. from Welch's method), evaluated on the same frequency grid.

    Returns NaN when the input PSD is constant: R^2 measures variance
    explained, and a constant input has no variance to explain (the
    ss_tot denominator is zero), so the metric is undefined there.
    """
    ss_res = np.sum((psd_input - psd_estimated) ** 2)
    ss_tot = np.sum((psd_input - np.mean(psd_input)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)
