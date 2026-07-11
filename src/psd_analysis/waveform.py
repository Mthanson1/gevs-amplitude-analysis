"""
Time-domain waveform synthesis from a single-sided PSD.

Implements the PSD -> Fourier-magnitude -> IFFT pipeline derived in the
report (Section 3.1), using NumPy's rfft/irfft convention with 1/N
scaling on the inverse transform:

    S1[k] = (2 / (N * fs)) * |X[k]|^2   =>   |X[k]| = N * sqrt(S1[k] * df / 2)

Random phases are applied per frequency bin; by the central limit theorem
the resulting time-domain amplitude distribution is asymptotically
Gaussian.
"""
from __future__ import annotations

import numpy as np


def frequency_grid(fs: float, duration: float) -> tuple[np.ndarray, int, float]:
    """Return (freqs, N, df) for a real signal of given duration and sample rate."""
    n_samples = int(fs * duration)
    freqs = np.fft.rfftfreq(n_samples, d=1 / fs)
    df = freqs[1] - freqs[0]
    return freqs, n_samples, df


def synthesize_waveform(
    psd: np.ndarray,
    n_samples: int,
    df: float,
    target_rms: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Synthesize one realization of a real time-domain waveform from a
    single-sided PSD via random-phase IFFT, rescaled to `target_rms`.

    Parameters
    ----------
    psd : np.ndarray
        Single-sided PSD values at each rfft frequency bin (g^2/Hz or
        equivalent units).
    n_samples : int
        Number of time-domain samples (N).
    df : float
        Frequency resolution (Hz).
    target_rms : float
        Desired RMS of the output signal; corrects small discretization
        differences between the continuous-integral RMS and the RMS of
        any single discretely-sampled realization.
    rng : np.random.Generator, optional
        Random generator for reproducibility. Defaults to a fresh
        default_rng().

    Returns
    -------
    signal : np.ndarray
        Real time-domain waveform of length n_samples, RMS-normalized to
        target_rms.
    """
    if rng is None:
        rng = np.random.default_rng()

    magnitude = n_samples * np.sqrt(psd * df / 2)
    phases = rng.uniform(0, 2 * np.pi, size=len(psd))
    # In-place multiply and dot-product RMS avoid two array-sized
    # temporaries; at report-scale N these are ~50 MB each per worker.
    spectrum = np.exp(1j * phases)
    spectrum *= magnitude

    signal = np.fft.irfft(spectrum, n=n_samples)
    current_rms = np.sqrt(np.dot(signal, signal) / signal.size)
    signal *= target_rms / current_rms
    return signal


def count_exceedances(signal: np.ndarray, threshold: float) -> int:
    """Number of samples with |signal| exceeding `threshold`."""
    return int(np.sum(np.abs(signal) > threshold))
