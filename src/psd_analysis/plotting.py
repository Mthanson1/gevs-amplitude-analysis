"""
Matplotlib figure builders reproducing each plot in the report. Each
function takes data and an output path, and saves a PNG. Kept separate
from computation so figures can be regenerated without rerunning the
(comparatively expensive) synthesis / Monte Carlo steps.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_psd_spec(breakpoints, save_path, title="Generalized Random Vibration Test Levels"):
    freqs = [p[0] for p in sorted(breakpoints, key=lambda x: x[0])]
    levels = [p[1] for p in sorted(breakpoints, key=lambda x: x[0])]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.loglog(freqs, levels, "o-", color="tab:blue")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Acceleration Spectral Density ($g^2/Hz$)")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_chebyshev_vs_gaussian(save_path, k_max=6.0, k_highlight=5.0):
    from .stats import chebyshev_bound, gaussian_two_sided_tail

    k = np.linspace(0.1, k_max, 400)
    cheb = [chebyshev_bound(ki) for ki in k]
    gauss = [gaussian_two_sided_tail(ki) for ki in k]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.semilogy(k, cheb, color="tab:red", label=r"Chebyshev Bound $1/k^2$")
    ax.semilogy(k, gauss, color="tab:blue", label=r"Gaussian Tail $2(1-\Phi(k))$")
    ax.axvline(k_highlight, color="black", linestyle=":", linewidth=1)
    ax.text(k_highlight + 0.05, 1e-1, f"k = {k_highlight:g}", rotation=90, va="bottom")
    ax.set_xlabel(r"k (multiples of $\sigma$)")
    ax.set_ylabel(r"Tail Probability $P(|X| \geq k\sigma)$")
    ax.set_title("Gaussian Tail vs. Chebyshev Bound")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_amplitude_histogram(signal, save_path, bins=200, sigma=None):
    """
    Amplitude histogram. If `sigma` is given, plot on a log density axis
    with the N(0, sigma^2) PDF overlaid, so agreement can be judged in the
    tails (where the exceedance statistics live) rather than only the core.
    """
    fig, ax = plt.subplots(figsize=(7, 5.5))
    density, edges, _ = ax.hist(signal, bins=bins, density=True, color="tab:blue", alpha=0.8,
                                label="Synthesized")
    if sigma is not None:
        x = np.linspace(edges[0], edges[-1], 600)
        ax.plot(x, np.exp(-x**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)),
                color="tab:orange", label=rf"$\mathcal{{N}}(0,\sigma^2)$, $\sigma$={sigma:.2f} g")
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(density[density > 0].min() * 0.5, 1e-9))
        ax.legend()
    ax.set_xlabel("Amplitude (g)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Amplitude Distribution")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_welch_verification(freqs_input, psd_input, freqs_welch, psd_welch, save_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.loglog(freqs_welch, psd_welch, label="Estimated PSD", color="tab:blue")
    ax.loglog(freqs_input, psd_input, label="Input PSD", color="tab:orange")
    # Zero-valued input bins are dropped by loglog but still stretch the
    # autoscaled x-axis; pin it to the estimate's frequency span instead.
    ax.set_xlim(freqs_welch[0] * 0.8, freqs_welch[-1] * 1.25)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"PSD ($g^2/Hz$)")
    ax.set_title("PSD Verification (Welch vs Input)")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_waveform_with_threshold(signal, fs, threshold, save_path, threshold_label="5xRMS"):
    t = np.arange(len(signal)) / fs
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, signal, color="tab:blue", linewidth=0.3)
    ax.axhline(threshold, color="red", linestyle="--", label=threshold_label)
    ax.axhline(-threshold, color="red", linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (g)")
    ax.set_title(f"Waveform with {threshold_label} Threshold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_monte_carlo_distribution(exceedance_fractions, save_path, title="Monte Carlo Simulation Results"):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.hist(exceedance_fractions * 100, bins=40, color="tab:blue", alpha=0.85)
    ax.set_xlabel("Percentage of Samples over Threshold")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_max_peak_distribution(peak_factors, nu0, duration, save_path, title="Distribution of Per-Test Maximum Peak",
                               delta=None):
    """
    Histogram of max|x|/sigma across realizations vs. the Rice/Poisson
    extreme-value PDF (and, if the bandwidth `delta` is given, Vanmarcke's
    clumping-corrected PDF).
    """
    from .peaks import max_peak_pdf, davenport_peak_factor, max_peak_cdf_vanmarcke

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.hist(peak_factors, bins=40, density=True, color="tab:blue", alpha=0.8, label="Monte Carlo")
    k = np.linspace(min(peak_factors) * 0.95, max(peak_factors) * 1.05, 400)
    ax.plot(k, max_peak_pdf(k, nu0, duration), color="tab:orange", label="Rice / Poisson theory")
    if delta is not None:
        cdf = max_peak_cdf_vanmarcke(k, nu0, duration, delta)
        ax.plot(k, np.gradient(cdf, k), color="tab:green", linestyle="--", label="Vanmarcke (clumping-corrected)")
    ax.axvline(davenport_peak_factor(nu0, duration), color="black", linestyle=":",
               label="Davenport expected max")
    ax.set_xlabel(r"Maximum peak over test, $\max|x|/\sigma$")
    ax.set_ylabel("Probability Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_sdof_response_psd(freqs, psd_in, fn_list, q, save_path):
    """Input PSD and SDOF response PSDs |H|^2 S_in for several natural frequencies."""
    from .response import response_psd

    band = psd_in > 0
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.loglog(freqs[band], psd_in[band], color="black", linewidth=2, label="Input (GEVS)")
    for fn in fn_list:
        ax.loglog(freqs[band], response_psd(freqs, psd_in, fn, q)[band], label=f"Response, $f_n$={fn:g} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"PSD ($g^2/Hz$)")
    ax.set_title(f"SDOF Response PSD (Q = {q:g})")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_grms_vs_fn(fn_grid, numeric, miles, input_rms, save_path):
    """Response G_RMS vs fn: numerical integration (lines) vs Miles (markers), per Q."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, q in enumerate(numeric):
        color = f"C{i}"
        ax.plot(fn_grid, numeric[q], color=color, label=f"Q={q:g} numerical")
        ax.plot(fn_grid[::4], np.asarray(miles[q])[::4], "o", color=color, markersize=4,
                label=f"Q={q:g} Miles")
    ax.axhline(input_rms, color="black", linestyle="--", label=f"Input RMS ({input_rms:.1f} g)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Natural frequency $f_n$ (Hz)")
    ax.set_ylabel(r"Response $G_{RMS}$ (g)")
    ax.set_title("SDOF Response RMS: Numerical vs. Miles' Equation")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_design_chart(fn_grid, expected_peak, three_sigma, input_threshold, save_path, duration=None):
    """Expected maximum response peak and 3-sigma response load vs fn, per Q."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, q in enumerate(expected_peak):
        color = f"C{i}"
        ax.plot(fn_grid, expected_peak[q], color=color, label=f"Q={q:g} expected max peak")
        ax.plot(fn_grid, three_sigma[q], color=color, linestyle="--", label=rf"Q={q:g} $3\sigma_{{out}}$")
    ax.axhline(input_threshold, color="black", linestyle=":", label=f"5 x input RMS ({input_threshold:.1f} g)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Natural frequency $f_n$ (Hz)")
    ax.set_ylabel("Response acceleration (g)")
    suffix = f" ({duration:g} s test)" if duration else ""
    ax.set_title("Peak SDOF Response to GEVS Input" + suffix)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_exceedance_vs_duration(durations, k_list, nu0_by_label, save_path):
    """P(max|x| >= k sigma within T) vs test duration T, for several k and crossing rates."""
    from .peaks import prob_max_exceeds

    fig, ax = plt.subplots(figsize=(7, 5.5))
    styles = ["-", "--", ":", "-."]
    for j, (label, nu0) in enumerate(nu0_by_label.items()):
        for i, k in enumerate(k_list):
            ax.semilogx(durations, prob_max_exceeds(k, nu0, durations), color=f"C{i}",
                        linestyle=styles[j % len(styles)], label=rf"k={k:g}, {label}")
    ax.set_xlabel("Test duration T (s)")
    ax.set_ylabel(r"$P(\max|x| \geq k\sigma$ during $T)$")
    ax.set_title("Probability of Reaching k-Sigma at Least Once")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
