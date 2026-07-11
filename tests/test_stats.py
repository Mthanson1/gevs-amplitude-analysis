import numpy as np
import pytest

from psd_analysis import chebyshev_bound, gaussian_two_sided_tail, wilson_interval, normal_ci_mean

# z for a two-sided 95% interval, quoted independently of scipy.
Z_95 = 1.959963984540054


def test_chebyshev_known_values():
    assert chebyshev_bound(5) == pytest.approx(0.04)
    assert chebyshev_bound(2) == pytest.approx(0.25)


def test_gaussian_tail_known_values():
    assert gaussian_two_sided_tail(0) == pytest.approx(1.0)
    assert gaussian_two_sided_tail(Z_95) == pytest.approx(0.05, rel=1e-9)
    # The report's headline number at the 5x threshold.
    assert gaussian_two_sided_tail(5) == pytest.approx(5.7330e-7, rel=1e-3)


def test_gaussian_tail_below_chebyshev_bound():
    for k in (1.5, 2.0, 3.0, 5.0):
        assert gaussian_two_sided_tail(k) < chebyshev_bound(k)


def test_wilson_textbook_value():
    # Published Wilson 95% interval for 5 successes in 10 trials.
    ci = wilson_interval(5, 10)
    assert ci["p_hat"] == pytest.approx(0.5)
    assert ci["lower"] == pytest.approx(0.2366, abs=2e-4)
    assert ci["upper"] == pytest.approx(0.7634, abs=2e-4)


def test_wilson_zero_successes():
    # With k=0 the Wilson lower bound collapses to exactly zero while the
    # upper bound stays strictly positive -- the property that makes it
    # usable for the rare-event counts in the report.
    ci = wilson_interval(0, 5000)
    assert ci["p_hat"] == 0.0
    assert ci["lower"] == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < ci["upper"] < 1e-2


def test_wilson_invalid_n_raises():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_normal_ci_hand_computed():
    ci = normal_ci_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    se = np.sqrt(2.5 / 5)
    assert ci["mean"] == pytest.approx(3.0)
    assert ci["std"] == pytest.approx(np.sqrt(2.5))
    assert ci["lower"] == pytest.approx(3.0 - Z_95 * se, rel=1e-9)
    assert ci["upper"] == pytest.approx(3.0 + Z_95 * se, rel=1e-9)