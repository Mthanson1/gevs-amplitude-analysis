"""Smoke tests: every figure builder writes a non-empty PNG without raising."""
import numpy as np

from psd_analysis import GEVS_BREAKPOINTS, plotting


def test_all_plot_functions_write_png(tmp_path):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=2048)
    freqs = np.linspace(1.0, 2500.0, 200)
    psd = np.abs(np.sin(freqs / 100.0)) + 0.01
    freqs_welch = np.linspace(20.0, 2000.0, 100)
    psd_welch = np.full(100, 0.1)

    calls = {
        "spec.png": lambda p: plotting.plot_psd_spec(GEVS_BREAKPOINTS, p),
        "cheb.png": lambda p: plotting.plot_chebyshev_vs_gaussian(p),
        "hist.png": lambda p: plotting.plot_amplitude_histogram(signal, p, bins=32),
        "welch.png": lambda p: plotting.plot_welch_verification(freqs, psd, freqs_welch, psd_welch, p),
        "wave.png": lambda p: plotting.plot_waveform_with_threshold(signal, 1000.0, 3.0, p),
        "mc.png": lambda p: plotting.plot_monte_carlo_distribution(rng.uniform(0, 1e-4, 50), p),
    }
    for name, make_plot in calls.items():
        path = tmp_path / name
        make_plot(path)
        assert path.exists() and path.stat().st_size > 0