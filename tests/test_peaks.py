import numpy as np
import pytest

from psd_analysis import (
    build_psd, frequency_grid, synthesize_waveform, count_level_crossings, zero_crossing_rate,
    expected_crossings, prob_max_exceeds, max_peak_cdf, max_peak_pdf, davenport_peak_factor,
    steinberg_cycles, spectral_bandwidth, max_peak_cdf_vanmarcke, expected_max_vanmarcke,
)


def test_zero_crossing_rate_flat_band():
    # Flat band [a, b]: nu0^2 = (b^3 - a^3) / (3 (b - a)).
    freqs = np.linspace(100.0, 200.0, 100001)
    psd = np.ones_like(freqs)
    expected = np.sqrt((200.0**3 - 100.0**3) / (3 * 100.0))
    assert zero_crossing_rate(freqs, psd) == pytest.approx(expected, rel=1e-6)


def test_crossing_formulas_consistent():
    nu0, T = 870.0, 120.0
    assert expected_crossings(5.0, nu0, T) == pytest.approx(2 * nu0 * T * np.exp(-12.5))
    assert expected_crossings(5.0, nu0, T, two_sided=False) == pytest.approx(nu0 * T * np.exp(-12.5))
    p = prob_max_exceeds(5.0, nu0, T)
    assert p == pytest.approx(1 - max_peak_cdf(5.0, nu0, T))
    assert 0.5 < p < 0.6
    # PDF integrates to ~1.
    k = np.linspace(2, 8, 20001)
    assert np.trapezoid(max_peak_pdf(k, nu0, T), k) == pytest.approx(1.0, abs=1e-3)


def test_davenport_close_to_poisson_median():
    nu0, T = 870.0, 120.0
    pf = davenport_peak_factor(nu0, T)
    assert 0.4 < max_peak_cdf(pf, nu0, T) < 0.7
    with pytest.raises(ValueError):
        davenport_peak_factor(0.1, 1.0)


def test_vanmarcke_reduces_to_cdf_bounds_and_below_poisson():
    nu0, T = 500.0, 120.0
    k = np.linspace(0, 8, 801)
    cdf = max_peak_cdf_vanmarcke(k, nu0, T, delta=0.2)
    assert np.all(np.diff(cdf) >= -1e-12) and cdf[0] == 0 and cdf[-1] == pytest.approx(1.0)
    # Clumping lowers the expected maximum relative to the Poisson estimate.
    assert expected_max_vanmarcke(nu0, T, 0.2) < davenport_peak_factor(nu0, T)


def test_bandwidth_narrow_vs_broad():
    freqs = np.linspace(1.0, 2000.0, 20001)
    broad = np.ones_like(freqs)
    narrow = np.exp(-((freqs - 500.0) / 5.0) ** 2)
    assert spectral_bandwidth(freqs, narrow) < 0.05 < spectral_bandwidth(freqs, broad)


def test_simulated_crossings_match_rice():
    fs = 20000.0
    freqs, n, df = frequency_grid(fs, 60.0)
    psd = build_psd(freqs, [(20.0, 0.026), (50.0, 0.16), (800.0, 0.16), (2000.0, 0.026)])
    x = synthesize_waveform(psd, n, df, rng=np.random.default_rng(3), method="gaussian")
    sigma = np.sqrt(np.trapezoid(psd, freqs))
    nu0 = zero_crossing_rate(freqs, psd)
    observed = count_level_crossings(x, 3.0 * sigma)
    expected = expected_crossings(3.0, nu0, 60.0)
    assert observed == pytest.approx(expected, rel=0.1)


def test_count_level_crossings_hand_case():
    x = np.array([0.0, 2.0, 2.5, 0.0, -3.0, 0.0, 3.0])
    assert count_level_crossings(x, 1.0) == 3
    assert count_level_crossings(np.array([5.0, 0.0]), 1.0) == 1


def test_steinberg_cycles():
    c = steinberg_cycles(100.0, 120.0)
    assert c["total"] == 12000.0
    assert c["1sigma"] + c["2sigma"] + c["3sigma"] == pytest.approx(0.9973 * 12000.0)
