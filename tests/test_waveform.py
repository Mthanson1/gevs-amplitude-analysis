import numpy as np
import pytest

from psd_analysis import build_psd, frequency_grid, synthesize_waveform, count_exceedances

# Flat single-segment spec with an analytic answer that needs no report:
# variance = 0.1 g^2/Hz x 100 Hz = 10, so RMS = sqrt(10).
FLAT_BREAKPOINTS = [(10.0, 0.1), (110.0, 0.1)]


@pytest.fixture(scope="module")
def flat_setup():
    freqs, n_samples, df = frequency_grid(fs=2048.0, duration=4.0)
    psd = build_psd(freqs, FLAT_BREAKPOINTS)
    return freqs, psd, n_samples, df


def test_output_rms_equals_target(flat_setup):
    _, psd, n_samples, df = flat_setup
    signal = synthesize_waveform(psd, n_samples, df, 3.0, rng=np.random.default_rng(0))
    assert len(signal) == n_samples
    assert np.isrealobj(signal)
    assert np.sqrt(np.mean(signal**2)) == pytest.approx(3.0, rel=1e-12)


def test_zero_mean(flat_setup):
    # The DC bin has zero PSD, so the synthesized signal has (numerically)
    # zero mean by construction.
    _, psd, n_samples, df = flat_setup
    signal = synthesize_waveform(psd, n_samples, df, 3.0, rng=np.random.default_rng(1))
    assert abs(np.mean(signal)) < 1e-10


def test_reproducible_with_seed(flat_setup):
    _, psd, n_samples, df = flat_setup
    a = synthesize_waveform(psd, n_samples, df, 3.0, rng=np.random.default_rng(7))
    b = synthesize_waveform(psd, n_samples, df, 3.0, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_no_out_of_band_content(flat_setup):
    # The input PSD is a brick wall, so the synthesized spectrum must be
    # zero (to numerical precision) outside the breakpoint range.
    freqs, psd, n_samples, df = flat_setup
    signal = synthesize_waveform(psd, n_samples, df, 3.0, rng=np.random.default_rng(2))
    spectrum = np.abs(np.fft.rfft(signal))
    out_of_band = (freqs < 10.0 - df) | (freqs > 110.0 + df)
    assert spectrum[out_of_band].max() < 1e-9 * spectrum.max()


def test_count_exceedances_hand_case():
    signal = np.array([0.5, -2.0, 1.5, -0.4])
    assert count_exceedances(signal, 1.0) == 2
    assert count_exceedances(signal, 2.5) == 0

def test_no_rescale_keeps_psd_variance(flat_setup):
    # Without target_rms, random-phase synthesis reproduces the PSD integral.
    _, psd, n_samples, df = flat_setup
    signal = synthesize_waveform(psd, n_samples, df, rng=np.random.default_rng(4))
    assert np.var(signal) == pytest.approx(10.0, rel=0.02)


def test_gaussian_method_variance_fluctuates_around_psd_integral(flat_setup):
    _, psd, n_samples, df = flat_setup
    variances = [np.var(synthesize_waveform(psd, n_samples, df, rng=np.random.default_rng(s), method="gaussian"))
                 for s in range(20)]
    assert np.mean(variances) == pytest.approx(10.0, rel=0.03)
    assert np.std(variances) > 0


def test_unknown_method_rejected(flat_setup):
    _, psd, n_samples, df = flat_setup
    with pytest.raises(ValueError):
        synthesize_waveform(psd, n_samples, df, method="nope")
