#!/usr/bin/env python3
"""
Generate every figure (and the summary tables) from the GEVS Random
Vibration Amplitude Analysis report, for the default NASA GEVS PSD or
any other breakpoint-defined PSD.

The analysis has three parts:
  1. Input statistics: per-sample Gaussian tail, Rice crossing rate, and
     the probability that the input reaches k*sigma at least once in a test.
  2. Time-domain synthesis and validation of the input waveform, plus a
     Monte Carlo of the per-test maximum input peak.
  3. SDOF response: Miles' equation vs. numerical integration, and a Monte
     Carlo of the per-test maximum response peak for several natural
     frequencies, summarized in a design chart.

Quick demo (small/fast, good for checking everything runs):
    python generate_all_figures.py --quick

Full reproduction of the report's numbers (2-minute record at 20 kHz):
    python generate_all_figures.py --n-jobs -1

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
    count_level_crossings,
    chebyshev_bound,
    gaussian_two_sided_tail,
    wilson_interval,
    normal_ci_mean,
    run_monte_carlo,
    welch_psd,
    psd_r_squared,
    response_psd,
    response_grms,
    miles_grms,
    apply_sdof,
    zero_crossing_rate,
    expected_crossings,
    prob_max_exceeds,
    davenport_peak_factor,
    steinberg_cycles,
    spectral_bandwidth,
    expected_max_vanmarcke,
    plotting,
    GEVS_BREAKPOINTS,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec-module", default=None, help="Python module containing breakpoint lists, e.g. examples.spec_configs")
    p.add_argument("--spec-name", default="GEVS_22_7KG", help="Name of the breakpoint list within --spec-module (default: GEVS_22_7KG)")
    p.add_argument("--fs", type=float, default=20000.0,
                   help="Sample rate in Hz (default 20000: 10 samples per cycle at 2 kHz, so sampled peaks sit within ~1%% of the continuous peak)")
    p.add_argument("--duration", type=float, default=120.0,
                   help="Test duration per axis in seconds (default 120, the GEVS qualification duration)")
    p.add_argument("--multipliers", type=str, default="3,4,5", help="Comma-separated sigma multipliers k to evaluate (default 3,4,5)")
    p.add_argument("--n-realizations", type=int, default=2000, help="Monte Carlo realizations for the input max-peak study (default 2000)")
    p.add_argument("--response-realizations", type=int, default=1000, help="Monte Carlo realizations per natural frequency for the response study (default 1000)")
    p.add_argument("--q", type=float, default=10.0, help="Amplification factor Q for the response Monte Carlo (default 10)")
    p.add_argument("--q-list", type=str, default="5,10,20", help="Q values for the design chart (default 5,10,20)")
    p.add_argument("--fn-list", type=str, default="100,200,500,1000", help="Natural frequencies (Hz) for the response Monte Carlo (default 100,200,500,1000)")
    p.add_argument("--fn-example", type=float, default=500.0, help="Natural frequency shown in the response max-peak histogram (default 500)")
    p.add_argument("--n-jobs", type=int, default=1, help="Worker processes for Monte Carlo. 1 = sequential (default), -1 = all CPU cores, or set an explicit count.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--outdir", default="figures", help="Output directory for figures and results (default: figures)")
    p.add_argument("--quick", action="store_true", help="Fast demo settings (small fs/duration/realizations) to sanity-check the pipeline")
    return p.parse_args()


def load_breakpoints(args):
    if args.spec_module is None:
        return GEVS_BREAKPOINTS, "NASA GEVS (Table 2.4-3, <22.7 kg)"
    module = importlib.import_module(args.spec_module)
    breakpoints = getattr(module, args.spec_name)
    return breakpoints, f"{args.spec_module}.{args.spec_name}"


def _floats(text):
    return [float(v) for v in text.split(",") if v.strip()]


def _clean(obj):
    """Make results JSON-safe: numpy scalars -> python, NaN -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def exceedance_fraction_summary(peak_factors, k_list, nu0, duration):
    """Fraction of tests whose max peak reached k*sigma, with Wilson CI and theory."""
    out = {}
    n = len(peak_factors)
    for k in k_list:
        hits = int(np.sum(peak_factors >= k))
        w = wilson_interval(hits, n)
        out[f"{k:g}"] = {
            "n_tests_reaching": hits,
            "fraction": w["p_hat"],
            "wilson_lower": w["lower"],
            "wilson_upper": w["upper"],
            "theory": float(prob_max_exceeds(k, nu0, duration)),
        }
    return out


def main():
    args = parse_args()

    if args.quick:
        args.fs = 10000.0
        args.duration = 10.0
        args.n_realizations = 100
        args.response_realizations = 50

    k_list = _floats(args.multipliers)
    q_list = _floats(args.q_list)
    fn_list = _floats(args.fn_list)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    breakpoints, spec_label = load_breakpoints(args)
    print(f"Spec: {spec_label}")
    print(f"Breakpoints: {breakpoints}")

    # --- 1. Input statistics ---------------------------------------------
    freqs, n_samples, df = frequency_grid(args.fs, args.duration)
    psd = build_psd(freqs, breakpoints)
    sigma = overall_grms(freqs, psd)
    nu0 = zero_crossing_rate(freqs, psd)
    print(f"Input sigma (PSD integral): {sigma:.4f} g; Rice zero up-crossing rate: {nu0:.1f} Hz")

    plotting.plot_psd_spec(breakpoints, outdir / "fig1_psd_spec.png")
    plotting.plot_chebyshev_vs_gaussian(outdir / "fig2_chebyshev_vs_gaussian.png", k_highlight=max(k_list))

    input_theory = {}
    for k in k_list:
        input_theory[f"{k:g}"] = {
            "chebyshev_bound": chebyshev_bound(k),
            "per_sample_tail": gaussian_two_sided_tail(k),
            "expected_crossings": float(expected_crossings(k, nu0, args.duration)),
            "p_reach_in_test": float(prob_max_exceeds(k, nu0, args.duration)),
            "p_reach_in_600s": float(prob_max_exceeds(k, nu0, 600.0)),
        }
    input_peak_factor_theory = davenport_peak_factor(nu0, args.duration)
    print(f"Davenport expected max input peak: {input_peak_factor_theory:.3f} sigma")

    # --- 2. Single-realization time-domain validation --------------------
    # Gaussian bin coefficients, no RMS rescaling: the realized variance,
    # PSD and tails are then genuine checks rather than imposed values.
    rng = np.random.default_rng(args.seed)
    signal = synthesize_waveform(psd, n_samples, df, rng=rng, method="gaussian")
    single = {
        "sample_variance": float(np.var(signal)),
        "theoretical_variance": sigma**2,
        "sample_mean": float(np.mean(signal)),
        "max_abs_over_sigma": float(np.max(np.abs(signal)) / sigma),
        "levels": {},
    }
    for k in k_list:
        a = k * sigma
        single["levels"][f"{k:g}"] = {
            "exceeding_samples": count_exceedances(signal, a),
            "expected_exceeding_samples": n_samples * gaussian_two_sided_tail(k),
            "crossings": count_level_crossings(signal, a),
            "expected_crossings": float(expected_crossings(k, nu0, args.duration)),
        }

    plotting.plot_amplitude_histogram(signal, outdir / "fig3_amplitude_histogram.png", sigma=sigma)

    nperseg = min(8192, n_samples)
    freqs_w, psd_w = welch_psd(signal, args.fs, nperseg=nperseg)
    # Restrict the comparison to the spec's frequency range: outside it the
    # input PSD is identically zero and the Welch estimate contains only
    # window-leakage skirts, which distort both the plot and the R^2.
    f_lo = min(f for f, _ in breakpoints)
    f_hi = max(f for f, _ in breakpoints)
    in_band = (freqs_w >= f_lo) & (freqs_w <= f_hi)
    freqs_w, psd_w = freqs_w[in_band], psd_w[in_band]
    psd_input_on_welch_grid = build_psd(freqs_w, breakpoints)
    single["welch_r2"] = psd_r_squared(psd_input_on_welch_grid, psd_w)
    single["welch_median_ratio"] = float(np.median(psd_w / psd_input_on_welch_grid))
    plotting.plot_welch_verification(freqs, psd, freqs_w, psd_w, outdir / "fig4_welch_verification.png")
    plotting.plot_waveform_with_threshold(
        signal, args.fs, max(k_list) * sigma, outdir / "fig5_waveform_threshold.png",
        threshold_label=f"{max(k_list):g} sigma",
    )
    print(f"Single run: variance {single['sample_variance']:.2f} (theory {sigma**2:.2f}), "
          f"max {single['max_abs_over_sigma']:.2f} sigma, Welch R^2 {single['welch_r2']:.4f}")

    # --- 2b. Monte Carlo: per-test maximum input peak ---------------------
    print(f"Input max-peak Monte Carlo ({args.n_realizations} realizations)...")
    input_max = run_monte_carlo(
        psd, n_samples, df, None, None, args.n_realizations, seed=args.seed,
        n_jobs=args.n_jobs, desc="Input max peak", statistic="max_abs", method="gaussian",
    )
    input_pf = input_max / sigma
    input_ci = normal_ci_mean(input_pf)
    plotting.plot_max_peak_distribution(
        input_pf, nu0, args.duration, outdir / "fig6_input_max_peak.png", delta=spectral_bandwidth(freqs, psd),
        title=f"Per-Test Maximum Input Peak ({args.n_realizations} tests of {args.duration:g} s)",
    )
    input_mc = {
        "mean_peak_factor": input_ci["mean"],
        "std_peak_factor": input_ci["std"],
        "ci95_lower": input_ci["lower"],
        "ci95_upper": input_ci["upper"],
        "davenport": input_peak_factor_theory,
        "vanmarcke": expected_max_vanmarcke(nu0, args.duration, spectral_bandwidth(freqs, psd)),
        "bandwidth_delta": spectral_bandwidth(freqs, psd),
        "fraction_reaching": exceedance_fraction_summary(input_pf, k_list, nu0, args.duration),
    }

    # --- 3. SDOF response ------------------------------------------------
    fn_grid = np.geomspace(max(f_lo, 20.0), f_hi, 80)
    numeric = {q: [response_grms(freqs, psd, fn, q) for fn in fn_grid] for q in q_list}
    miles = {q: [miles_grms(fn, q, build_psd([fn], breakpoints)[0]) for fn in fn_grid] for q in q_list}
    plotting.plot_grms_vs_fn(fn_grid, numeric, miles, sigma, outdir / "fig8_grms_vs_fn.png")
    plotting.plot_sdof_response_psd(freqs, psd, fn_list, args.q, outdir / "fig7_sdof_response_psd.png")

    expected_peak, three_sigma = {}, {}
    for q in q_list:
        expected_peak[q], three_sigma[q] = [], []
        for fn, g in zip(fn_grid, numeric[q]):
            nu_out = zero_crossing_rate(freqs, response_psd(freqs, psd, fn, q))
            expected_peak[q].append(g * davenport_peak_factor(nu_out, args.duration))
            three_sigma[q].append(3 * g)
    plotting.plot_design_chart(fn_grid, expected_peak, three_sigma, 5 * sigma,
                               outdir / "fig10_design_chart.png", duration=args.duration)
    plotting.plot_exceedance_vs_duration(
        np.geomspace(1, 3600, 200), k_list,
        {"input": nu0, f"response fn={args.fn_example:g} Hz": zero_crossing_rate(
            freqs, response_psd(freqs, psd, args.fn_example, args.q))},
        outdir / "fig11_exceedance_vs_duration.png",
    )

    response_rows = []
    example_pf = None
    for i, fn in enumerate(fn_list):
        s_out = response_psd(freqs, psd, fn, args.q)
        g_num = overall_grms(freqs, s_out)
        g_miles = miles_grms(fn, args.q, build_psd([fn], breakpoints)[0])
        nu_out = zero_crossing_rate(freqs, s_out)
        delta_out = spectral_bandwidth(freqs, s_out)
        print(f"Response Monte Carlo fn={fn:g} Hz, Q={args.q:g} ({args.response_realizations} realizations)...")
        peaks = run_monte_carlo(
            psd, n_samples, df, None, None, args.response_realizations, seed=args.seed + 100 + i,
            n_jobs=args.n_jobs, desc=f"Response fn={fn:g}", statistic="max_abs", method="gaussian",
            sdof=(fn, args.q),
        )
        pf = peaks / g_num
        ci = normal_ci_mean(pf)
        if fn == args.fn_example:
            example_pf, example_nu, example_delta = pf, nu_out, delta_out
        response_rows.append({
            "fn": fn,
            "q": args.q,
            "input_psd_at_fn": float(build_psd([fn], breakpoints)[0]),
            "grms_numerical": g_num,
            "grms_miles": g_miles,
            "miles_error_pct": 100 * (g_miles - g_num) / g_num,
            "nu0_response": nu_out,
            "bandwidth_delta": delta_out,
            "davenport_peak_factor": davenport_peak_factor(nu_out, args.duration),
            "vanmarcke_peak_factor": expected_max_vanmarcke(nu_out, args.duration, delta_out),
            "mc_mean_peak_factor": ci["mean"],
            "mc_ci95_lower": ci["lower"],
            "mc_ci95_upper": ci["upper"],
            "mc_mean_peak_g": ci["mean"] * g_num,
            "three_sigma_g": 3 * g_num,
            "fraction_reaching": exceedance_fraction_summary(pf, k_list, nu_out, args.duration),
            "steinberg_cycles": steinberg_cycles(fn, args.duration),
        })

    if example_pf is None:
        # fn_example not in fn_list: run it separately for the histogram.
        s_out = response_psd(freqs, psd, args.fn_example, args.q)
        example_nu = zero_crossing_rate(freqs, s_out)
        example_delta = spectral_bandwidth(freqs, s_out)
        peaks = run_monte_carlo(
            psd, n_samples, df, None, None, args.response_realizations, seed=args.seed + 99,
            n_jobs=args.n_jobs, desc="Response example", statistic="max_abs", method="gaussian",
            sdof=(args.fn_example, args.q),
        )
        example_pf = peaks / overall_grms(freqs, s_out)
    plotting.plot_max_peak_distribution(
        example_pf, example_nu, args.duration, outdir / "fig9_response_max_peak.png", delta=example_delta,
        title=f"Per-Test Maximum Response Peak ($f_n$={args.fn_example:g} Hz, Q={args.q:g})",
    )

    # Numerical check that time-domain SDOF filtering reproduces |H|^2 S_in.
    y = apply_sdof(signal, args.fs, args.fn_example, args.q)
    response_check = {
        "fn": args.fn_example,
        "q": args.q,
        "sample_rms": float(np.sqrt(np.mean(y**2))),
        "theory_rms": response_grms(freqs, psd, args.fn_example, args.q),
    }

    results = {
        "spec": spec_label,
        "fs": args.fs,
        "duration": args.duration,
        "n_samples_per_realization": n_samples,
        "n_realizations_input": args.n_realizations,
        "n_realizations_response": args.response_realizations,
        "input_sigma": sigma,
        "input_nu0": nu0,
        "input_theory": input_theory,
        "single_run": single,
        "input_max_peak_mc": input_mc,
        "response_time_domain_check": response_check,
        "response": response_rows,
    }
    with open(outdir / "results_summary.json", "w") as f:
        json.dump(_clean(results), f, indent=2)

    print(f"\nDone. Figures and results_summary.json written to {outdir}/")
    print(f"Input: mean max peak {input_ci['mean']:.3f} sigma (Davenport {input_peak_factor_theory:.3f})")
    for row in response_rows:
        print(f"fn={row['fn']:g} Hz: G_RMS {row['grms_numerical']:.2f} g (Miles {row['grms_miles']:.2f}), "
              f"mean max peak {row['mc_mean_peak_factor']:.3f} sigma = {row['mc_mean_peak_g']:.1f} g "
              f"(Davenport {row['davenport_peak_factor']:.3f}, Vanmarcke {row['vanmarcke_peak_factor']:.3f})")


if __name__ == "__main__":
    main()
