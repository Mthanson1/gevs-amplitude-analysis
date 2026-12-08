import os

import numpy as np

from psd_analysis import build_psd, frequency_grid, run_monte_carlo
from psd_analysis import monte_carlo

FLAT_BREAKPOINTS = [(10.0, 0.1), (100.0, 0.1)]
TARGET_RMS = 1.0
# 2x RMS threshold so exceedances actually occur (~4.6% of samples),
# making the returned fractions informative rather than all zero.
THRESHOLD = 2.0


def _setup(fs=512.0, duration=1.0):
    freqs, n_samples, df = frequency_grid(fs, duration)
    psd = build_psd(freqs, FLAT_BREAKPOINTS)
    return psd, n_samples, df


def test_sequential_reproducible():
    psd, n_samples, df = _setup()
    kwargs = dict(seed=1, n_jobs=1, show_progress=False)
    a = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 8, **kwargs)
    b = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 8, **kwargs)
    np.testing.assert_array_equal(a, b)
    assert np.all((a >= 0) & (a <= 1))
    assert a.mean() > 0


def test_parallel_matches_sequential_and_restores_env(monkeypatch):
    # The docstring promises results do not depend on n_jobs; this is the
    # regression guard for the whole worker-spawn path.
    thread_vars = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    for var in thread_vars:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")

    psd, n_samples, df = _setup()
    seq = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 8,
                          seed=2, n_jobs=1, show_progress=False)
    par = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 8,
                          seed=2, n_jobs=2, show_progress=False)
    np.testing.assert_array_equal(seq, par)

    # A caller-set thread variable survives; the ones run_monte_carlo
    # added for its workers are removed again.
    assert os.environ["OMP_NUM_THREADS"] == "3"
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert var not in os.environ


def test_memory_cap_clamps_auto_workers(monkeypatch):
    # With (mocked) almost no available memory, n_jobs=-1 must clamp to a
    # single worker yet still complete and match the sequential result.
    monkeypatch.setattr(monte_carlo, "_available_memory_bytes", lambda: 1)
    psd, n_samples, df = _setup()
    par = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 4,
                          seed=3, n_jobs=-1, show_progress=False)
    seq = run_monte_carlo(psd, n_samples, df, TARGET_RMS, THRESHOLD, 4,
                          seed=3, n_jobs=1, show_progress=False)
    np.testing.assert_array_equal(par, seq)


def test_available_memory_probe():
    available = monte_carlo._available_memory_bytes()
    assert available is None or available > 0

def test_max_abs_statistic_and_sdof_parallel_matches_sequential():
    psd, n_samples, df = _setup()
    kwargs = dict(statistic="max_abs", method="gaussian", sdof=(40.0, 10.0), show_progress=False)
    seq = run_monte_carlo(psd, n_samples, df, None, None, 6, seed=5, n_jobs=1, **kwargs)
    par = run_monte_carlo(psd, n_samples, df, None, None, 6, seed=5, n_jobs=2, **kwargs)
    np.testing.assert_array_equal(seq, par)
    assert np.all(seq > 0)
