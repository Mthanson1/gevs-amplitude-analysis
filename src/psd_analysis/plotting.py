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


def plot_amplitude_histogram(signal, save_path, bins=200):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.hist(signal, bins=bins, density=True, color="tab:blue", alpha=0.8)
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
