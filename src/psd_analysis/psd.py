"""
Piecewise PSD construction from breakpoint pairs.

Specs like NASA GEVS define a random vibration PSD as a sequence of
(frequency, level) breakpoints connected by constant dB/octave slopes.
A constant dB/octave slope is exactly a straight line in log(frequency)
vs. log(PSD) space, so any such spec -- GEVS or otherwise -- can be
reconstructed exactly by linearly interpolating in log-log space between
consecutive breakpoints. This module implements that construction so the
rest of the pipeline is not tied to the specific GEVS numbers.
"""
from __future__ import annotations

import numpy as np


def build_psd(freqs: np.ndarray, breakpoints: list[tuple[float, float]]) -> np.ndarray:
    """
    Construct a piecewise log-log-linear PSD evaluated at `freqs`.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency bins (Hz) at which to evaluate the PSD, e.g. from
        np.fft.rfftfreq. Must be >= 0.
    breakpoints : list of (freq_hz, psd_level) tuples
        The spec's breakpoints, e.g. GEVS Table 2.4-3:
        [(20, 0.026), (50, 0.16), (800, 0.16), (2000, 0.026)]
        Need not be sorted; frequencies must be > 0 and unique.

    Returns
    -------
    psd : np.ndarray
        PSD value at each entry of `freqs`. Zero outside the breakpoint
        range, matching how GEVS-style specs are defined (no content
        below the first or above the last breakpoint).
    """
    bp = sorted(breakpoints, key=lambda pair: pair[0])
    bp_freqs = np.array([p[0] for p in bp], dtype=float)
    bp_levels = np.array([p[1] for p in bp], dtype=float)

    if np.any(bp_freqs <= 0) or np.any(bp_levels <= 0):
        raise ValueError("Breakpoint frequencies and PSD levels must be strictly positive.")
    if len(set(bp_freqs)) != len(bp_freqs):
        raise ValueError("Breakpoint frequencies must be unique.")

    log_bp_f = np.log10(bp_freqs)
    log_bp_p = np.log10(bp_levels)

    freqs = np.asarray(freqs, dtype=float)
    psd = np.zeros_like(freqs)

    in_range = (freqs >= bp_freqs[0]) & (freqs <= bp_freqs[-1])
    with np.errstate(divide="ignore"):
        log_f = np.log10(np.where(freqs > 0, freqs, 1.0))
    interp_log_p = np.interp(log_f, log_bp_f, log_bp_p)
    psd[in_range] = 10 ** interp_log_p[in_range]

    return psd


def overall_grms(freqs: np.ndarray, psd: np.ndarray) -> float:
    """
    Overall RMS (g_RMS) implied by a PSD sampled on a frequency grid,
    via trapezoidal integration: sigma^2 = integral of PSD df.
    """
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    variance = trapezoid_fn(psd, freqs)
    return float(np.sqrt(variance))


# Convenience constant: NASA GEVS Table 2.4-3 breakpoints (payload < 22.7 kg).
GEVS_BREAKPOINTS = [
    (20.0, 0.026),
    (50.0, 0.16),
    (800.0, 0.16),
    (2000.0, 0.026),
]
