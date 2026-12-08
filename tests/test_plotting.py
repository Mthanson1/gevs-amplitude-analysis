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
        "hist_log.png": lambda p: plotting.plot_amplitude_histogram(signal, p, bins=32, sigma=1.0),
        "maxpk.png": lambda p: plotting.plot_max_peak_distribution(rng.normal(4.5, 0.3, 50), 500.0, 60.0, p, delta=0.3),
        "sdof.png": lambda p: plotting.plot_sdof_response_psd(freqs, psd, [200.0, 800.0], 10.0, p),
        "grms.png": lambda p: plotting.plot_grms_vs_fn(freqs_welch, {10.0: psd_welch}, {10.0: psd_welch}, 1.0, p),
        "design.png": lambda p: plotting.plot_design_chart(freqs_welch, {10.0: psd_welch}, {10.0: psd_welch}, 2.0, p, duration=120),
        "dur.png": lambda p: plotting.plot_exceedance_vs_duration(np.geomspace(1, 100, 20), [3.0, 5.0], {"a": 100.0}, p),
    }
    for name, make_plot in calls.items():
        path = tmp_path / name
        make_plot(path)
        assert path.exists() and path.stat().st_size > 0