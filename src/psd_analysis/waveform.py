"""
Time-domain waveform synthesis from a single-sided PSD.

Implements the PSD -> Fourier-magnitude -> IFFT pipeline derived in the
report (Section 3.1), using NumPy's rfft/irfft convention with 1/N
scaling on the inverse transform:

    S1[k] = (2 / (N * fs)) * |X[k]|^2   =>   |X[k]| = N * sqrt(S1[k] * df / 2)

Two synthesis methods are offered:

* ``"random_phase"``: deterministic magnitudes with uniform random phases
  (a random-phase multisine). Its RMS is identical in every realization
  (Parseval) and its amplitude is strictly bounded, so it is only
  asymptotically Gaussian (central limit theorem).
* ``"gaussian"``: independent complex-Gaussian bin coefficients (Rayleigh
  magnitudes, uniform phases). Each realization is then *exactly* a
  sample of a stationary Gaussian process with the given PSD, so tail
  statistics do not rely on the CLT, and the realized variance fluctuates
  around the PSD integral as it would for a real random process.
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
    target_rms: float | None = None,
    rng: np.random.Generator | None = None,
    method: str = "random_phase",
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
    target_rms : float or None
        If given, rescale the output to exactly this RMS. Leave as None to
        keep the RMS implied by the PSD (recommended: rescaling makes the
        realized variance a consequence of the scaling rather than a check
        of the synthesis, and with method="gaussian" it would remove the
        natural realization-to-realization variance fluctuation).
    rng : np.random.Generator, optional
        Random generator for reproducibility. Defaults to a fresh
        default_rng().
    method : {"random_phase", "gaussian"}
        Synthesis method; see module docstring.

    Returns
    -------
    signal : np.ndarray
        Real time-domain waveform of length n_samples (RMS-normalized to
        target_rms if given).
    """
    if rng is None:
        rng = np.random.default_rng()

    spectrum = synthesize_spectrum(psd, n_samples, df, rng=rng, method=method)
    signal = np.fft.irfft(spectrum, n=n_samples)
    if target_rms is not None:
        current_rms = np.sqrt(np.dot(signal, signal) / signal.size)
        signal *= target_rms / current_rms
    return signal


def synthesize_spectrum(
    psd: np.ndarray,
    n_samples: int,
    df: float,
    rng: np.random.Generator | None = None,
    method: str = "random_phase",
) -> np.ndarray:
    """
    Random rfft-domain spectrum X[k] whose irfft is a waveform with the
    given single-sided PSD. Exposed separately so a transfer function
    (e.g. an SDOF transmissibility) can be applied before the inverse FFT.
    """
    if rng is None:
        rng = np.random.default_rng()
    magnitude = n_samples * np.sqrt(psd * df / 2)
    if method == "random_phase":
        phases = rng.uniform(0, 2 * np.pi, size=len(psd))
        # In-place multiply avoids an array-sized temporary; at
        # report-scale N these are ~50 MB each per worker.
        spectrum = np.exp(1j * phases)
    elif method == "gaussian":
        # E|c|^2 = 1, so E|X[k]|^2 = magnitude^2 and the expected PSD
        # matches the input exactly.
        spectrum = (rng.standard_normal(len(psd)) + 1j * rng.standard_normal(len(psd))) / np.sqrt(2)
    else:
        raise ValueError(f"Unknown synthesis method: {method!r}")
    spectrum *= magnitude
    # DC and Nyquist bins of a real signal are real-valued; irfft discards
    # their imaginary parts, so keep them real explicitly.
    spectrum[0] = spectrum[0].real
    if n_samples % 2 == 0:
        spectrum[-1] = spectrum[-1].real
    return spectrum


def count_exceedances(signal: np.ndarray, threshold: float) -> int:
    """Number of samples with |signal| exceeding `threshold`."""
    return int(np.sum(np.abs(signal) > threshold))


def count_level_crossings(signal: np.ndarray, threshold: float) -> int:
    """
    Number of distinct excursions of |signal| above `threshold`, i.e. entries
    into the region |x| > threshold (crossings of +threshold upward and of
    -threshold downward). Unlike count_exceedances, this does not depend on
    the sample rate once the waveform is adequately sampled, and it is the
    quantity predicted by Rice's formula.
    """
    above = np.abs(signal) > threshold
    entries = np.count_nonzero(above[1:] & ~above[:-1])
    return int(entries + (1 if above[0] else 0))
