#!/usr/bin/env python3
"""
Generate every figure (and the summary tables) from the GEVS Random
Vibration Amplitude Analysis report, for the default NASA GEVS PSD or
any other breakpoint-defined PSD.

Quick demo (small/fast, good for checking everything runs):
    python generate_all_figures.py --quick

Full reproduction of the report's numbers (slow -- a 10-minute record at
10 kHz is 6,000,000 samples per realization, x5000 Monte Carlo runs):
    python generate_all_figures.py --fs 10000 --duration 600 \
        --n-realizations 5000 --rms-target 14.1

Custom PSD (any spec defined by frequency/level breakpoints):
    python generate_all_figures.py --spec-module examples.spec_configs \
        --spec-name EXAMPLE_ALTERNATE_SPEC
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

# Headless backend: this script only writes PNGs, and the default TkAgg
# backend crashes (Tcl_AsyncDelete) when figures are garbage-collected
# while ProcessPoolExecutor helper threads are running.
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from psd_analysis import (  # noqa: E402
    build_psd,
    overall_grms,
    frequency_grid,
    synthesize_waveform,
    count_exceedances,
    chebyshev_bound,
    gaussian_two_sided_tail,
    wilson_interval,
    normal_ci_mean,
    run_monte_carlo,
    welch_psd,
    psd_r_squared,
    plotting,
    GEVS_BREAKPOINTS,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec-module", default=None, help="Python module containing breakpoint lists, e.g. examples.spec_configs")
    p.add_argument("--spec-name", default="GEVS_22_7KG", help="Name of the breakpoint list within --spec-module (default: GEVS_22_7KG)")
    p.add_argument("--fs", type=float, default=10000.0, help="Sample rate in Hz (default 10000, matches report)")
    p.add_argument("--duration", type=float, default=600.0, help="Record duration in seconds (default 600, matches report)")
    p.add_argument("--rms-target", type=float, default=None, help="Override target RMS (g). Default: computed from the PSD integral.")
    p.add_argument("--primary-multiplier", type=float, default=5.0, help="Primary RMS multiplier threshold (default 5)")
    p.add_argument("--compare-multiplier", type=float, default=4.0, help="Comparison RMS multiplier threshold (default 4)")
    p.add_argument("--n-realizations", type=int, default=5000, help="Monte Carlo realizations (default 5000, matches report)")
    p.add_argument("--n-jobs", type=int, default=1, help="Worker processes for Monte Carlo. 1 = sequential (default), -1 = all CPU cores, or set an explicit count.")
    p.add_argument("--rare-event-threshold", type=float, default=1e-6, help="Indicator threshold for the Wilson interval, as a fraction (default 1e-6 = 1-per-million)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--outdir", default="figures", help="Output directory for figures and results (default: figures)")
    p.add_argument("--quick", action="store_true", help="Fast demo settings (small fs/duration/n-realizations) to sanity-check the pipeline")
    return p.parse_args()


def load_breakpoints(args):
    if args.spec_module is None:
        return GEVS_BREAKPOINTS, "NASA GEVS (Table 2.4-3, <22.7 kg)"
    module = importlib.import_module(args.spec_module)
    breakpoints = getattr(module, args.spec_name)
    return breakpoints, f"{args.spec_module}.{args.spec_name}"


def main():
    args = parse_args()

    if args.quick:
        args.fs = 5000.0
        args.duration = 5.0
        args.n_realizations = 200

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    breakpoints, spec_label = load_breakpoints(args)
    print(f"Spec: {spec_label}")
    print(f"Breakpoints: {breakpoints}")

    # --- PSD construction -------------------------------------------------
    freqs, n_samples, df = frequency_grid(args.fs, args.duration)
    psd = build_psd(freqs, breakpoints)
    continuous_rms = overall_grms(freqs, psd)
    target_rms = args.rms_target if args.rms_target is not None else continuous_rms
    print(f"Continuous-integral RMS: {continuous_rms:.4f} g")
    print(f"Target RMS used for synthesis: {target_rms:.4f} g")

    plotting.plot_psd_spec(breakpoints, outdir / "fig1_psd_spec.png")

    # --- Chebyshev vs. Gaussian tail bound ---------------------------------
    plotting.plot_chebyshev_vs_gaussian(outdir / "fig2_chebyshev_vs_gaussian.png", k_highlight=args.primary_multiplier)
    cheb_bound = chebyshev_bound(args.primary_multiplier)
    gauss_tail = gaussian_two_sided_tail(args.primary_multiplier)
    print(f"Chebyshev bound at k={args.primary_multiplier:g}: {cheb_bound:.4%}")
    print(f"Gaussian tail at k={args.primary_multiplier:g}: {gauss_tail:.4e}")

    # --- Single-realization time-domain validation -------------------------
    rng = np.random.default_rng(args.seed)
    signal = synthesize_waveform(psd, n_samples, df, target_rms, rng=rng)
    threshold = args.primary_multiplier * target_rms
    n_exceed = count_exceedances(signal, threshold)
    empirical_prob = n_exceed / n_samples
    computed_rms = float(np.sqrt(np.mean(signal**2)))

    plotting.plot_amplitude_histogram(signal, outdir / "fig3_amplitude_histogram.png")

    nperseg = min(4096, n_samples)
    freqs_w, psd_w = welch_psd(signal, args.fs, nperseg=nperseg)
    # Restrict the comparison to the spec's frequency range: outside it the
    # input PSD is identically zero and the Welch estimate contains only
    # window-leakage skirts, which distort both the plot and the R^2.
    f_lo = min(f for f, _ in breakpoints)
    f_hi = max(f for f, _ in breakpoints)
    in_band = (freqs_w >= f_lo) & (freqs_w <= f_hi)
    freqs_w, psd_w = freqs_w[in_band], psd_w[in_band]
    psd_input_on_welch_grid = build_psd(freqs_w, breakpoints)
    r2 = psd_r_squared(psd_input_on_welch_grid, psd_w)
    print(f"Welch PSD verification R^2 (in spec band {f_lo:g}-{f_hi:g} Hz): {r2:.4f}")
    plotting.plot_welch_verification(freqs, psd, freqs_w, psd_w, outdir / "fig4_welch_verification.png")

    plotting.plot_waveform_with_threshold(
        signal, args.fs, threshold, outdir / "fig5_waveform_threshold.png",
        threshold_label=f"{args.primary_multiplier:g}xRMS",
    )

    single_run_summary = {
        "n_exceedance_events": n_exceed,
        "empirical_exceedance_probability": empirical_prob,
        "computed_rms": computed_rms,
        "amplitude_mean": float(np.mean(signal)),
        "amplitude_variance": float(np.var(signal)),
        # NaN (undefined R^2, e.g. a flat spec) becomes null: json.dump
        # would otherwise emit a bare NaN token, which is not valid JSON.
        "psd_r2_error": r2 if np.isfinite(r2) else None,
    }

    # --- Monte Carlo: primary multiplier ------------------------------------
    print(f"Running Monte Carlo ({args.n_realizations} realizations) for {args.primary_multiplier:g}x threshold...")
    mc_primary = run_monte_carlo(
        psd, n_samples, df, target_rms, threshold, args.n_realizations, seed=args.seed,
        n_jobs=args.n_jobs, desc=f"Monte Carlo ({args.primary_multiplier:g}x)",
    )
    plotting.plot_monte_carlo_distribution(
        mc_primary, outdir / "fig6_monte_carlo_primary.png",
        title=f"Monte Carlo Simulation Results for {args.n_realizations} Samples",
    )
    ci_primary = normal_ci_mean(mc_primary)
    k_rare = int(np.sum(mc_primary < args.rare_event_threshold))
    wilson_primary = wilson_interval(k_rare, args.n_realizations)

    # --- Monte Carlo: comparison multiplier ---------------------------------
    threshold_cmp = args.compare_multiplier * target_rms
    print(f"Running Monte Carlo ({args.n_realizations} realizations) for {args.compare_multiplier:g}x threshold...")
    mc_compare = run_monte_carlo(
        psd, n_samples, df, target_rms, threshold_cmp, args.n_realizations, seed=args.seed + 1,
        n_jobs=args.n_jobs, desc=f"Monte Carlo ({args.compare_multiplier:g}x)",
    )
    plotting.plot_monte_carlo_distribution(
        mc_compare, outdir / "fig7_monte_carlo_compare.png",
        title=f"Monte Carlo Simulation Results for {args.n_realizations} Samples ({args.compare_multiplier:g}x Threshold)",
    )
    ci_compare = normal_ci_mean(mc_compare)

    # --- Results summary -----------------------------------------------------
    results = {
        "spec": spec_label,
        "fs": args.fs,
        "duration": args.duration,
        "n_samples_per_realization": n_samples,
        "n_realizations": args.n_realizations,
        "target_rms": target_rms,
        "primary_multiplier": args.primary_multiplier,
        "compare_multiplier": args.compare_multiplier,
        "single_run": single_run_summary,
        "chebyshev_bound_primary": cheb_bound,
        "gaussian_tail_primary": gauss_tail,
        "monte_carlo_primary": {
            "mean_exceedance_pct": ci_primary["mean"] * 100,
            "ci95_lower_pct": ci_primary["lower"] * 100,
            "ci95_upper_pct": ci_primary["upper"] * 100,
            "rare_event_threshold": args.rare_event_threshold,
            "k_below_rare_threshold": k_rare,
            "p_hat_below_rare_threshold": wilson_primary["p_hat"],
            "wilson_p": wilson_primary["p_wilson"],
            "wilson_ci_lower": wilson_primary["lower"],
            "wilson_ci_upper": wilson_primary["upper"],
        },
        "monte_carlo_compare": {
            "mean_exceedance_pct": ci_compare["mean"] * 100,
            "ci95_lower_pct": ci_compare["lower"] * 100,
            "ci95_upper_pct": ci_compare["upper"] * 100,
        },
    }

    with open(outdir / "results_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Figures and results_summary.json written to {outdir}/")
    print(f"Single-run exceedances: {n_exceed} (empirical prob {empirical_prob:.3e})")
    print(f"Monte Carlo mean exceedance rate ({args.primary_multiplier:g}x): {ci_primary['mean']:.3e}")
    print(f"Monte Carlo mean exceedance rate ({args.compare_multiplier:g}x): {ci_compare['mean']:.3e}")


if __name__ == "__main__":
    main()
