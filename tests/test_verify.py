import numpy as np
import pytest

from psd_analysis import (
    GEVS_BREAKPOINTS,
    build_psd,
    frequency_grid,
    synthesize_waveform,
    welch_psd,
    psd_r_squared,
)

FLAT_BREAKPOINTS = [(10.0, 0.1), (110.0, 0.1)]


def test_r_squared_perfect_fit():
    x = np.array([1.0, 2.0, 3.0])
    assert psd_r_squared(x, x) == pytest.approx(1.0)


def test_r_squared_constant_input_is_nan():
    # R^2 is undefined for a constant input PSD (zero total variance);
    # the guard returns NaN rather than dividing by zero.
    flat = np.full(5, 0.1)
    assert np.isnan(psd_r_squared(flat, flat))
    assert np.isnan(psd_r_squared(flat, np.array([0.1, 0.2, 0.1, 0.2, 0.1])))


def test_r_squared_hand_computed():
    # ss_res = 1, ss_tot = 2 -> R^2 = 0.5
    assert psd_r_squared(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])) == pytest.approx(0.5)


def test_welch_recovers_flat_level():
    fs = 2048.0
    freqs, n_samples, df = frequency_grid(fs, duration=8.0)
    psd = build_psd(freqs, FLAT_BREAKPOINTS)
    signal = synthesize_waveform(psd, n_samples, df, np.sqrt(10.0), rng=np.random.default_rng(3))
    freqs_w, psd_w = welch_psd(signal, fs, nperseg=1024)
    # Interior of the band, clear of the estimator's leakage skirts.
    interior = (freqs_w >= 20.0) & (freqs_w <= 100.0)
    assert psd_w[interior].mean() == pytest.approx(0.1, rel=0.1)


def test_welch_r_squared_in_band():
    # End-to-end: synthesize from the GEVS spec, re-estimate with Welch,
    # and require a good in-band fit. (Uses GEVS rather than the flat
    # spec because R^2 is undefined for a constant input PSD.)
    fs = 4096.0
    freqs, n_samples, df = frequency_grid(fs, duration=4.0)
    psd = build_psd(freqs, GEVS_BREAKPOINTS)
    signal = synthesize_waveform(psd, n_samples, df, 14.1, rng=np.random.default_rng(4))
    freqs_w, psd_w = welch_psd(signal, fs, nperseg=1024)
    in_band = (freqs_w >= 20.0) & (freqs_w <= 2000.0)
    r2 = psd_r_squared(build_psd(freqs_w[in_band], GEVS_BREAKPOINTS), psd_w[in_band])
    assert r2 > 0.8