"""
Single-degree-of-freedom (SDOF) base-excitation response.

A component with natural frequency fn and amplification Q = 1/(2*zeta),
mounted on a base driven by acceleration x(t), has absolute response
acceleration y(t) with frequency response (r = f/fn):

    H(f) = (1 + i*2*zeta*r) / (1 - r^2 + i*2*zeta*r)

so the response PSD is S_out(f) = |H(f)|^2 S_in(f). For a lightly damped
system and an input PSD that is roughly flat across the half-power band,
the response variance reduces to Miles' equation:

    G_RMS = sqrt( (pi/2) * fn * Q * S_in(fn) )
"""
from __future__ import annotations

import numpy as np

from .psd import overall_grms


def sdof_transfer(freqs: np.ndarray, fn: float, q: float) -> np.ndarray:
    """Complex absolute-acceleration transmissibility H(f) of a base-excited SDOF."""
    if fn <= 0 or q <= 0:
        raise ValueError("fn and Q must be positive")
    zeta = 1.0 / (2.0 * q)
    r = np.asarray(freqs, dtype=float) / fn
    return (1 + 2j * zeta * r) / (1 - r**2 + 2j * zeta * r)


def sdof_transmissibility_sq(freqs: np.ndarray, fn: float, q: float) -> np.ndarray:
    """Power transmissibility |H(f)|^2."""
    return np.abs(sdof_transfer(freqs, fn, q)) ** 2


def response_psd(freqs: np.ndarray, psd_in: np.ndarray, fn: float, q: float) -> np.ndarray:
    """Response PSD S_out(f) = |H(f)|^2 S_in(f)."""
    return sdof_transmissibility_sq(freqs, fn, q) * psd_in


def response_grms(freqs: np.ndarray, psd_in: np.ndarray, fn: float, q: float) -> float:
    """Response RMS by numerical integration of |H|^2 S_in (no Miles assumptions)."""
    return overall_grms(freqs, response_psd(freqs, psd_in, fn, q))


def miles_grms(fn: float, q: float, psd_at_fn: float) -> float:
    """Miles' equation: G_RMS = sqrt(pi/2 * fn * Q * S_in(fn))."""
    return float(np.sqrt(np.pi / 2 * fn * q * psd_at_fn))


def apply_sdof(signal: np.ndarray, fs: float, fn: float, q: float) -> np.ndarray:
    """
    Filter a base-acceleration time history through the SDOF transfer
    function in the frequency domain. Synthesized waveforms are periodic in
    their record length, so this circular (FFT) filtering is exact and has
    no start-up transient.
    """
    n = len(signal)
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    return np.fft.irfft(np.fft.rfft(signal) * sdof_transfer(freqs, fn, q), n=n)
