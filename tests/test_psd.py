import numpy as np
import pytest

from psd_analysis import build_psd, overall_grms, GEVS_BREAKPOINTS


def test_gevs_overall_rms_matches_report():
    """
    The report's closed-form integral gives sigma = sqrt(200) = 14.14 g
    for the GEVS breakpoints. A fine frequency grid should reproduce
    this to within a small numerical tolerance.
    """
    freqs = np.linspace(0, 2100, 2_000_000)
    psd = build_psd(freqs, GEVS_BREAKPOINTS)
    rms = overall_grms(freqs, psd)
    assert rms == pytest.approx(14.14, abs=0.02)


def test_psd_zero_outside_breakpoint_range():
    freqs = np.array([1.0, 10.0, 2500.0, 5000.0])
    psd = build_psd(freqs, GEVS_BREAKPOINTS)
    assert np.all(psd == 0.0)


def test_psd_exact_at_breakpoints():
    freqs = np.array([20.0, 50.0, 800.0, 2000.0])
    psd = build_psd(freqs, GEVS_BREAKPOINTS)
    expected = np.array([0.026, 0.16, 0.16, 0.026])
    np.testing.assert_allclose(psd, expected, rtol=1e-10)


def test_loglog_interpolation_matches_power_law():
    """
    Between 20 and 50 Hz the GEVS spec follows PSD = 0.026*(f/20)^1.98308.
    Verify the generic log-log interpolation reproduces this at a
    midpoint frequency.
    """
    f_mid = 35.0
    expected = 0.026 * (f_mid / 20) ** 1.98308
    psd = build_psd(np.array([f_mid]), GEVS_BREAKPOINTS)
    assert psd[0] == pytest.approx(expected, rel=1e-6)


def test_unsorted_breakpoints_accepted():
    shuffled = [GEVS_BREAKPOINTS[2], GEVS_BREAKPOINTS[0], GEVS_BREAKPOINTS[3], GEVS_BREAKPOINTS[1]]
    freqs = np.array([35.0])
    psd_sorted = build_psd(freqs, GEVS_BREAKPOINTS)
    psd_shuffled = build_psd(freqs, shuffled)
    np.testing.assert_allclose(psd_sorted, psd_shuffled)


def test_duplicate_frequency_raises():
    bad = [(20.0, 0.026), (20.0, 0.05), (2000.0, 0.026)]
    with pytest.raises(ValueError):
        build_psd(np.array([20.0]), bad)
