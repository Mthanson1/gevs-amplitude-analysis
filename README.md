# GEVS Random Vibration Amplitude Analysis

Python implementation accompanying the report *"NASA GEVS Random Vibration
Amplitude Analysis"* (Mathew Hanson). Reproduces every figure and summary
statistic in the report, and generalizes beyond NASA GEVS: any random
vibration PSD defined by frequency/level breakpoints (the standard way specs
like GEVS, MIL-STD-810, or launch-vehicle-specific profiles are published)
can be dropped in.

**The core question the report (and this code) addresses:** GEVS publishes a
single RMS acceleration value (14.1 g) for its generic random vibration
qualification test. Designing hardware to survive only that RMS level is
statistically insufficient since a random process regularly produces
instantaneous accelerations well above its RMS value. This repo builds the
PSD, synthesizes representative time-domain waveforms, and runs a Monte
Carlo analysis to show that **5*RMS** is a statistically defensible design
threshold, while **4*RMS** is not (its exceedance rate is ~100x higher).

## How the PSD is built

Specs like GEVS define breakpoints connected by constant dB/octave slopes.
A constant dB/octave slope is a straight line in log(frequency) vs.
log(PSD) space, so any such spec can be reconstructed exactly by linear
interpolation in log-log space between consecutive breakpoints. No manual
piecewise power-law formula needed per spec. This is implemented in
[`src/psd_analysis/psd.py`](src/psd_analysis/psd.py) and is what lets this
code work with **any** breakpoint-defined PSD, not just GEVS.

```python
from psd_analysis import build_psd
import numpy as np

breakpoints = [(20, 0.026), (50, 0.16), (800, 0.16), (2000, 0.026)]  # GEVS
freqs = np.linspace(1, 3000, 10000)
psd = build_psd(freqs, breakpoints)
```

## Installation

```bash
git clone https://github.com/Mthanson1/gevs-amplitude-analysis.git
cd gevs-amplitude-analysis
pip install -r requirements.txt
```

Requires Python 3.10+ (uses `list[tuple[...]]` style type hints).

## Usage

Quick sanity-check run (small/fast settings, ~seconds):

```bash
python generate_all_figures.py --quick
```

Full reproduction of the report's exact numbers (10-minute record at 10 kHz,
5000 Monte Carlo realizations. This is slow, expect a long runtime):

```bash
python generate_all_figures.py --fs 10000 --duration 600 --n-realizations 5000
```

Both Monte Carlo runs show a live `tqdm` progress bar. To parallelize across
CPU cores (recommended for the full-fidelity run above):

```bash
python generate_all_figures.py --fs 10000 --duration 600 --n-realizations 5000 --n-jobs -1
```

`--n-jobs -1` uses all available cores, automatically capped so the workers'
combined memory footprint stays within 60% of available memory (an explicit
integer is respected as given). Each worker process is seeded independently
via `numpy.random.SeedSequence`, so results are reproducible and identical
regardless of `--n-jobs`.

Run against a different PSD (add your own breakpoint list to
[`examples/spec_configs.py`](examples/spec_configs.py), or point at your own
module):

```bash
python generate_all_figures.py --spec-module examples.spec_configs --spec-name EXAMPLE_ALTERNATE_SPEC
```

Each run writes to `--outdir` (default `figures/`):

- `fig1_psd_spec.png` -- PSD/ASD breakpoint plot
- `fig2_chebyshev_vs_gaussian.png` -- Chebyshev bound vs. Gaussian tail probability
- `fig3_amplitude_histogram.png` -- amplitude distribution of one synthesized waveform
- `fig4_welch_verification.png` -- Welch-estimated PSD vs. input PSD
- `fig5_waveform_threshold.png` -- time-domain waveform with +/-5*RMS threshold
- `fig6_monte_carlo_primary.png` -- Monte Carlo exceedance-rate distribution (5*RMS)
- `fig7_monte_carlo_compare.png` -- Monte Carlo exceedance-rate distribution (4*RMS)
- `results_summary.json` -- all computed statistics (the report's Tables 2-4, generalized)

### Useful flags

| Flag | Default | Meaning |
|---|---|---|
| `--fs` | 10000 | Sample rate (Hz) |
| `--duration` | 600 | Record length (s) -- must give enough Nyquist headroom above your PSD's highest breakpoint |
| `--rms-target` | (computed) | Override target RMS; default is the PSD's own continuous-integral RMS |
| `--primary-multiplier` | 5 | The RMS multiplier being validated (e.g. "5xRMS") |
| `--compare-multiplier` | 4 | A second multiplier to compare against |
| `--n-realizations` | 5000 | Monte Carlo sample size |
| `--n-jobs` | 1 | Monte Carlo worker processes. `1` = sequential, `-1` = all CPU cores, or set an explicit count |
| `--rare-event-threshold` | 1e-6 | Indicator threshold (fraction) for the Wilson interval, e.g. 1e-6 = "1-per-million" |
| `--seed` | 42 | RNG seed |
| `--quick` | off | Overrides fs/duration/n-realizations with small fast values |

## Package structure

```
src/psd_analysis/
    psd.py           PSD construction from breakpoints (log-log interpolation)
    waveform.py      PSD -> Fourier magnitude (Parseval) -> IFFT synthesis
    stats.py         Chebyshev bound, Gaussian tail probability, Wilson interval
    monte_carlo.py   Repeated waveform synthesis + exceedance-rate sampling
    verify.py        Welch re-estimation + R^2 goodness-of-fit
    plotting.py      Figure builders for all 7 report figures
examples/
    spec_configs.py  GEVS breakpoints + an example alternate spec
tests/
    conftest.py      Headless matplotlib backend + src path for the suite
    test_*.py        One test module per library module
generate_all_figures.py   Main CLI entry point
```

## Method summary

1. **PSD construction** -- log-log linear interpolation between spec breakpoints (`psd.py`).
2. **Waveform synthesis** -- convert the single-sided PSD to Fourier magnitudes via
   Parseval's theorem, assign uniform random phases per bin, and inverse-FFT to get
   a real time-domain waveform; rescale to the target RMS (`waveform.py`).
3. **Analytical bounds** -- Chebyshev's inequality (distribution-agnostic) and the
   Gaussian two-sided tail probability (since CLT makes the synthesized amplitude
   distribution asymptotically Gaussian) (`stats.py`).
4. **Verification** -- Welch's method re-estimates the PSD from the synthesized
   waveform and is compared to the input PSD via R^2 over the spec's frequency
   band (`verify.py`).
5. **Monte Carlo** -- repeat synthesis across many independent realizations to
   build a sampling distribution of the exceedance rate, with a normal-approximation
   CI on the mean and a Wilson score interval for the probability of rare-event
   thresholds (`monte_carlo.py`, `stats.py`).

See the full report for the closed-form derivations behind each step.

## Testing

```bash
pytest tests/
```

The suite covers every library module and runs in a few seconds:

- `test_psd.py` -- PSD construction against the report's closed-form GEVS
  results: overall RMS sqrt(200) ~ 14.14 g, exact breakpoint levels, the
  log-log power-law interpolation, and unsorted/duplicate breakpoint handling
- `test_stats.py` -- Chebyshev bound, Gaussian tail, and Wilson interval
  against textbook and hand-computed values
- `test_waveform.py` -- synthesis RMS, zero mean, seed reproducibility, and
  brick-wall band limiting, using a flat spec with an analytic RMS
- `test_monte_carlo.py` -- sequential and parallel runs give bit-identical
  results, thread-count environment variables are restored, and the memory
  cap clamps `n_jobs=-1`
- `test_verify.py` -- Welch recovers a known flat PSD level; R^2 guard for
  constant input PSDs
- `test_plotting.py` -- every figure builder writes a non-empty PNG

## License

MIT -- see [LICENSE](LICENSE).
