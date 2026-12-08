# GEVS Random Vibration Amplitude Analysis

Python implementation accompanying the report *"NASA GEVS Random Vibration
Amplitude Analysis"* (Mathew Hanson). Reproduces every figure and summary
statistic in the report, and generalizes beyond NASA GEVS: any random
vibration PSD defined by frequency/level breakpoints (the standard way specs
like GEVS, MIL-STD-810, or launch-vehicle-specific profiles are published)
can be dropped in.

**The core question the report (and this code) addresses:** GEVS publishes a
single RMS acceleration value (14.1 g) for its generic random vibration
qualification test. What load should hardware actually be designed for?
The analysis shows that:

1. A per-sample exceedance probability (e.g. 5.7e-7 at 5 sigma) is not the
   probability that a *test* exceeds that level. Using Rice's level-crossing
   rate (nu0 = 870 Hz for GEVS), the input reaches +/-5 sigma at least once in
   about 54% of 2-minute qualification tests, and its expected maximum is
   about 5 sigma.
2. Hardware is loaded by its structural *response*, not by the base input.
   An SDOF component (Miles' equation / numerical integration of
   |H|^2 S_in) with Q = 10 in the GEVS band has a response RMS 1-3x the input
   RMS, and an expected peak of about 4.5-5 response sigma per test,
   up to roughly 200 g, well above "5 x input RMS" (70.7 g).

Design loads should therefore be derived from the response RMS with a
duration-dependent peak factor (or the conventional 3 sigma load plus a
factor of safety, and a fatigue analysis), not from a multiple of the input
RMS.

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

Full reproduction of the report's numbers (2-minute test at 20 kHz, 2000
input and 4 x 1000 response Monte Carlo realizations), parallelized across
CPU cores:

```bash
python generate_all_figures.py --n-jobs -1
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
- `fig2_chebyshev_vs_gaussian.png` -- Chebyshev bound vs. per-sample Gaussian tail
- `fig3_amplitude_histogram.png` -- amplitude distribution (log density) vs. N(0, sigma^2)
- `fig4_welch_verification.png` -- Welch-estimated PSD vs. input PSD
- `fig5_waveform_threshold.png` -- time-domain waveform with +/-5 sigma levels
- `fig6_input_max_peak.png` -- Monte Carlo distribution of the per-test maximum input peak vs. theory
- `fig7_sdof_response_psd.png` -- SDOF response PSDs |H|^2 S_in
- `fig8_grms_vs_fn.png` -- response RMS vs. natural frequency: numerical vs. Miles' equation
- `fig9_response_max_peak.png` -- Monte Carlo distribution of the per-test maximum response peak
- `fig10_design_chart.png` -- expected maximum response and 3 sigma load vs. fn, per Q
- `fig11_exceedance_vs_duration.png` -- P(reach k sigma during the test) vs. test duration
- `results_summary.json` -- every number quoted in the report's tables

### Useful flags

| Flag | Default | Meaning |
|---|---|---|
| `--fs` | 20000 | Sample rate (Hz); 10 samples/cycle at 2 kHz keeps sampled peaks within ~1% |
| `--duration` | 120 | Test duration per axis (s); GEVS qualification is 2 min/axis |
| `--multipliers` | 3,4,5 | Sigma multipliers k evaluated throughout |
| `--n-realizations` | 2000 | Input max-peak Monte Carlo sample size |
| `--response-realizations` | 1000 | Response Monte Carlo sample size per natural frequency |
| `--q` | 10 | Amplification factor for the response Monte Carlo |
| `--q-list` | 5,10,20 | Q values on the design chart |
| `--fn-list` | 100,200,500,1000 | Natural frequencies (Hz) for the response Monte Carlo |
| `--fn-example` | 500 | Natural frequency shown in the response histogram |
| `--n-jobs` | 1 | Monte Carlo worker processes. `1` = sequential, `-1` = all CPU cores, or set an explicit count |
| `--seed` | 42 | RNG seed |
| `--quick` | off | Small fast settings to sanity-check the pipeline |

## Package structure

```
src/psd_analysis/
    psd.py           PSD construction from breakpoints (log-log interpolation)
    waveform.py      PSD -> Fourier coefficients (Parseval) -> IFFT synthesis;
                     random-phase or Gaussian (Rayleigh-magnitude) coefficients
    response.py      SDOF transmissibility, response PSD/RMS, Miles' equation
    peaks.py         Rice crossing rate, P(max >= k sigma), Davenport and
                     Vanmarcke expected maxima, Steinberg cycle counts
    stats.py         Chebyshev bound, Gaussian tail probability, Wilson interval
    monte_carlo.py   Repeated synthesis: exceedance rate or per-test max peak,
                     of the input or of an SDOF response
    verify.py        Welch re-estimation + R^2 goodness-of-fit
    plotting.py      Figure builders for all report figures
examples/
    spec_configs.py  GEVS breakpoints + an example alternate spec
tests/
    conftest.py      Headless matplotlib backend + src path for the suite
    test_*.py        One test module per library module
generate_all_figures.py   Main CLI entry point
```

## Method summary

1. **PSD construction**: log-log linear interpolation between spec breakpoints (`psd.py`).
2. **Input statistics**: variance from the PSD integral, per-sample Gaussian tail,
   Rice zero-crossing rate, and the Poisson/Davenport/Vanmarcke distribution of the
   maximum over the test duration (`peaks.py`).
3. **Waveform synthesis**: single-sided PSD -> Fourier magnitudes via Parseval,
   with independent complex-Gaussian coefficients so each realization is exactly
   a Gaussian process sample; no RMS rescaling, so variance, PSD (Welch) and
   tails are genuine checks (`waveform.py`, `verify.py`).
4. **SDOF response**: |H(f)|^2 S_in(f), numerically integrated and compared with
   Miles' equation; time-domain filtering in the frequency domain (`response.py`).
5. **Monte Carlo**: the per-test maximum |x| or |y| across many independent
   realizations, compared with extreme-value theory, with normal CIs on the mean
   and Wilson intervals on the fraction of tests reaching k sigma
   (`monte_carlo.py`, `stats.py`).

See the full report for the closed-form derivations behind each step.

## Testing

```bash
pytest tests/
```

The suite covers every library module and runs in a few seconds:

- `test_psd.py` -- PSD construction against the report's closed-form GEVS
  results: overall RMS sqrt(199.8) ~ 14.14 g, exact breakpoint levels, the
  log-log power-law interpolation, and unsorted/duplicate breakpoint handling
- `test_stats.py` -- Chebyshev bound, Gaussian tail, and Wilson interval
  against textbook and hand-computed values
- `test_waveform.py` -- synthesis RMS, zero mean, seed reproducibility,
  brick-wall band limiting, un-rescaled variance, and Gaussian-coefficient
  variance fluctuation, using a flat spec with an analytic RMS
- `test_response.py` -- transmissibility limits (1, 1+Q^2), Miles vs. numerical
  integration, and time-domain filtering vs. the response PSD
- `test_peaks.py` -- Rice crossing rate for a flat band, crossing/CDF/PDF
  consistency, Davenport and Vanmarcke behaviour, bandwidth parameter, and
  simulated level crossings vs. Rice
- `test_monte_carlo.py` -- sequential and parallel runs give bit-identical
  results (including the max-peak/SDOF mode), thread-count environment
  variables are restored, and the memory cap clamps `n_jobs=-1`
- `test_verify.py` -- Welch recovers a known flat PSD level; R^2 guard for
  constant input PSDs
- `test_plotting.py` -- every figure builder writes a non-empty PNG

## License

MIT -- see [LICENSE](LICENSE).
