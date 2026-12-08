import numpy as np
import pytest

from psd_analysis import (
    build_psd, frequency_grid, synthesize_waveform, sdof_transfer, sdof_transmissibility_sq,
    response_psd, response_grms, miles_grms, apply_sdof,
)

FLAT = [(10.0, 0.1), (2000.0, 0.1)]


def test_transmissibility_limits():
    fn, q = 200.0, 10.0
    assert sdof_transmissibility_sq(np.array([1e-3]), fn, q)[0] == pytest.approx(1.0, rel=1e-6)
    # At resonance |H|^2 = 1 + Q^2 for absolute acceleration.
    assert sdof_transmissibility_sq(np.array([fn]), fn, q)[0] == pytest.approx(1 + q**2, rel=1e-12)
    assert sdof_transmissibility_sq(np.array([10 * fn]), fn, q)[0] < 0.05


def test_invalid_parameters():
    with pytest.raises(ValueError):
        sdof_transfer(np.array([1.0]), 0.0, 10.0)


def test_miles_matches_numerical_on_flat_input():
    # Flat input well beyond the half-power band: Miles' assumptions hold.
    freqs = np.linspace(0.0, 4000.0, 400001)
    psd = build_psd(freqs, FLAT)
    numeric = response_grms(freqs, psd, 300.0, 10.0)
    assert miles_grms(300.0, 10.0, 0.1) == pytest.approx(numeric, rel=0.02)


def test_time_domain_filter_matches_response_psd():
    fs = 8192.0
    freqs, n, df = frequency_grid(fs, 8.0)
    psd = build_psd(freqs, FLAT)
    x = synthesize_waveform(psd, n, df, rng=np.random.default_rng(0))
    y = apply_sdof(x, fs, 300.0, 10.0)
    theory = response_grms(freqs, psd, 300.0, 10.0)
    assert np.sqrt(np.mean(y**2)) == pytest.approx(theory, rel=0.05)
    assert np.all(response_psd(freqs, psd, 300.0, 10.0) >= 0)
