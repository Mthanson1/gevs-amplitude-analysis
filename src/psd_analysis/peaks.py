"""
Peak and extreme-value statistics of a stationary Gaussian process.

The relevant design question is not "what fraction of samples exceed a
level" (that depends on the sample rate) but "how likely is the process
to reach a level at least once during a test of duration T". For a zero-mean
stationary Gaussian process with one-sided PSD S(f) and variance sigma^2:

* Rice's zero up-crossing rate:
      nu0 = sqrt( int f^2 S(f) df / int S(f) df )
* Mean rate of up-crossings of +k*sigma: nu0 * exp(-k^2/2); counting both
  +k*sigma and -k*sigma, the mean number of |x| crossings of k*sigma in T is
      E[N_k] = 2 * nu0 * T * exp(-k^2/2)
* Treating high-level crossings as a Poisson process (accurate for k >~ 3):
      P(max |x| >= k*sigma during T) = 1 - exp(-E[N_k])
* Expected largest |x| (Davenport, n = 2*nu0*T):
      E[max]/sigma = sqrt(2 ln n) + 0.5772 / sqrt(2 ln n)
"""
from __future__ import annotations

import numpy as np

EULER_GAMMA = 0.5772156649


def _trapezoid(y, x):
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def zero_crossing_rate(freqs: np.ndarray, psd: np.ndarray) -> float:
    """Rice's mean zero up-crossing rate nu0 (Hz)."""
    m0 = _trapezoid(psd, freqs)
    m2 = _trapezoid(np.asarray(freqs) ** 2 * psd, freqs)
    return float(np.sqrt(m2 / m0))


def expected_crossings(k, nu0: float, duration: float, two_sided: bool = True):
    """Mean number of crossings of the level k*sigma (|x| if two_sided) in `duration`."""
    k = np.asarray(k, dtype=float)
    factor = 2.0 if two_sided else 1.0
    return factor * nu0 * duration * np.exp(-(k**2) / 2)


def prob_max_exceeds(k, nu0: float, duration: float, two_sided: bool = True):
    """Poisson-crossing probability that max |x| (or max x) reaches k*sigma within `duration`."""
    return 1.0 - np.exp(-expected_crossings(k, nu0, duration, two_sided))


def max_peak_cdf(k, nu0: float, duration: float, two_sided: bool = True):
    """CDF of max|x|/sigma over `duration`: P(max < k*sigma)."""
    return np.exp(-expected_crossings(k, nu0, duration, two_sided))


def max_peak_pdf(k, nu0: float, duration: float, two_sided: bool = True):
    """PDF of max|x|/sigma over `duration` (derivative of max_peak_cdf)."""
    k = np.asarray(k, dtype=float)
    n_k = expected_crossings(k, nu0, duration, two_sided)
    return k * n_k * np.exp(-n_k)


def davenport_peak_factor(nu0: float, duration: float, two_sided: bool = True) -> float:
    """Expected largest peak, in multiples of sigma, over `duration`."""
    n = (2.0 if two_sided else 1.0) * nu0 * duration
    if n <= 1:
        raise ValueError("nu0 * duration must exceed 1 for the asymptotic formula")
    root = np.sqrt(2 * np.log(n))
    return float(root + EULER_GAMMA / root)


def steinberg_cycles(fn: float, duration: float) -> dict:
    """
    Steinberg three-band cycle counts for a narrowband response at fn:
    68.3% of cycles at 1 sigma, 27.1% at 2 sigma, 4.33% at 3 sigma.
    """
    total = fn * duration
    return {"1sigma": 0.683 * total, "2sigma": 0.271 * total, "3sigma": 0.0433 * total, "total": total}


def spectral_bandwidth(freqs: np.ndarray, psd: np.ndarray) -> float:
    """
    Vanmarcke bandwidth parameter delta = sqrt(1 - m1^2 / (m0 m2)), where
    m_i = int f^i S(f) df. delta -> 0 for a narrowband process (e.g. a
    lightly damped SDOF response) and is larger for broadband processes.
    """
    f = np.asarray(freqs)
    m0 = _trapezoid(psd, f)
    m1 = _trapezoid(f * psd, f)
    m2 = _trapezoid(f**2 * psd, f)
    return float(np.sqrt(max(0.0, 1 - m1**2 / (m0 * m2))))


def max_peak_cdf_vanmarcke(k, nu0: float, duration: float, delta: float, two_sided: bool = True):
    """
    Vanmarcke (1975) CDF of max|x|/sigma, which corrects the Poisson
    assumption for the clumping of crossings in narrowband processes:

        F(k) = (1 - e^{-k^2/2}) exp( -n nu0 T (1 - exp(-sqrt(pi/2) delta_e k)) / (e^{k^2/2} - 1) )

    with delta_e = delta^1.2 and n = 2 for |x| (1 for x).
    """
    k = np.asarray(k, dtype=float)
    delta_e = delta**1.2
    n = 2.0 if two_sided else 1.0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        rate = n * nu0 * duration * (1 - np.exp(-np.sqrt(np.pi / 2) * delta_e * k)) / np.expm1(k**2 / 2)
        cdf = -np.expm1(-(k**2) / 2) * np.exp(-rate)
    return np.where(k > 0, np.nan_to_num(cdf, nan=0.0), 0.0)


def expected_max_vanmarcke(nu0: float, duration: float, delta: float, two_sided: bool = True) -> float:
    """Expected max|x|/sigma under the Vanmarcke CDF: E = int_0^inf (1 - F(k)) dk."""
    k = np.linspace(0.0, 10.0, 20001)
    return _trapezoid(1 - max_peak_cdf_vanmarcke(k, nu0, duration, delta, two_sided), k)
