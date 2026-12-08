"""
Monte Carlo simulation across many independent waveform realizations,
with optional multiprocessing and a progress bar. Each realization yields
one statistic: either the fraction of samples exceeding a threshold, or
the largest absolute value in the record (the per-test maximum peak),
optionally after filtering through an SDOF response.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - exercised only when tqdm is absent
    def tqdm(iterable, total=None, desc=None):
        if desc:
            print(f"{desc}...")
        return iterable

from .waveform import synthesize_waveform, count_exceedances, synthesize_spectrum
from .response import sdof_transfer

# Populated once per worker by _init_worker, so the large PSD array is
# sent to each worker once rather than once per task.
_worker_state: dict = {}


def _available_memory_bytes() -> int | None:
    """Best-effort available memory in bytes, or None if undeterminable."""
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            # Available commit charge, not physical RAM: Windows raises
            # MemoryError once the commit limit is hit even with free RAM.
            return int(status.ullAvailPageFile)
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def _simulate_one(psd, n_samples, df, target_rms, threshold, rng, statistic, method, sdof) -> float:
    if sdof is None:
        signal = synthesize_waveform(psd, n_samples, df, target_rms, rng=rng, method=method)
    else:
        fn, q = sdof
        spectrum = synthesize_spectrum(psd, n_samples, df, rng=rng, method=method)
        spectrum *= sdof_transfer(np.arange(len(psd)) * df, fn, q)
        signal = np.fft.irfft(spectrum, n=n_samples)
        if target_rms is not None:
            signal *= target_rms / np.sqrt(np.dot(signal, signal) / signal.size)
    if statistic == "exceedance":
        return count_exceedances(signal, threshold) / n_samples
    if statistic == "max_abs":
        return float(np.max(np.abs(signal)))
    raise ValueError(f"Unknown statistic: {statistic!r}")


def _init_worker(psd, n_samples, df, target_rms, statistic, method, sdof) -> None:
    _worker_state.update(psd=psd, n_samples=n_samples, df=df, target_rms=target_rms,
                         statistic=statistic, method=method, sdof=sdof)


def _run_one(args: tuple[float, int]) -> float:
    threshold, seed = args
    st = _worker_state
    return _simulate_one(st["psd"], st["n_samples"], st["df"], st["target_rms"], threshold,
                         np.random.default_rng(seed), st["statistic"], st["method"], st["sdof"])


def run_monte_carlo(
    psd: np.ndarray,
    n_samples: int,
    df: float,
    target_rms: float | None,
    threshold: float | None,
    n_realizations: int,
    seed: int | None = None,
    n_jobs: int = 1,
    show_progress: bool = True,
    desc: str = "Monte Carlo",
    statistic: str = "exceedance",
    method: str = "random_phase",
    sdof: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Run `n_realizations` independent waveform syntheses and return one
    statistic per realization as an array of length n_realizations.

    Parameters
    ----------
    target_rms : float or None
        Rescale each realization (after any SDOF filtering) to this RMS;
        None keeps the RMS implied by the PSD.
    threshold : float or None
        Level for statistic="exceedance"; ignored for "max_abs".
    statistic : {"exceedance", "max_abs"}
        "exceedance": fraction of samples with |signal| > threshold.
        "max_abs": largest |signal| in the record (per-test maximum).
    method : {"random_phase", "gaussian"}
        Waveform synthesis method (see waveform.synthesize_waveform).
    sdof : (fn, Q) or None
        If given, return the statistic of the SDOF absolute-acceleration
        response to the synthesized base input instead of the input.
    n_jobs : int
        Number of worker processes. 1 = sequential (default, no
        multiprocessing overhead -- good for small/quick runs). -1 = use
        all available CPU cores. Any other positive int = that many
        worker processes.
    show_progress : bool
        Show a tqdm progress bar.
    desc : str
        Label shown on the progress bar.
    """
    # Independent, non-overlapping random streams per realization via
    # SeedSequence, regardless of sequential/parallel execution, so
    # results are reproducible and don't depend on n_jobs.
    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = seed_sequence.spawn(n_realizations)

    if n_jobs == 1:
        results = np.empty(n_realizations, dtype=float)
        iterator = range(n_realizations)
        if show_progress:
            iterator = tqdm(iterator, total=n_realizations, desc=desc)
        for i in iterator:
            rng = np.random.default_rng(child_seeds[i])
            results[i] = _simulate_one(psd, n_samples, df, target_rms, threshold,
                                                    rng, statistic, method, sdof)
        return results

    workers = os.cpu_count() if n_jobs == -1 else n_jobs
    if n_jobs == -1:
        # Cap the automatic worker count so n_jobs=-1 cannot exhaust
        # memory: each worker peaks at ~10x the PSD array (FFT synthesis
        # temporaries) plus interpreter baseline, and only 60% of the
        # available memory is budgeted so other applications keep
        # headroom. An explicit n_jobs is respected as given.
        per_worker_bytes = 10 * psd.nbytes + 150 * 1024**2
        available = _available_memory_bytes()
        if available is not None:
            memory_cap = int(0.6 * available / per_worker_bytes)
            workers = max(1, min(workers, memory_cap))
    workers = min(workers, n_realizations)
    tasks = [(threshold, child_seeds[i]) for i in range(n_realizations)]
    results = np.empty(n_realizations, dtype=float)

    # Single-threaded math libraries in the workers (children inherit
    # the environment at spawn). With every core already occupied, BLAS
    # threads add no speedup, but each one reserves buffers and workers
    # x threads of committed-but-unused memory can exhaust the Windows
    # commit limit. Variables the caller already set are kept.
    thread_vars = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    added_vars = [v for v in thread_vars if v not in os.environ]
    for var in added_vars:
        os.environ[var] = "1"
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(psd, n_samples, df, target_rms, statistic, method, sdof),
        ) as executor:
            futures = {executor.submit(_run_one, task): i for i, task in enumerate(tasks)}
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=n_realizations, desc=desc)
            for future in iterator:
                i = futures[future]
                results[i] = future.result()
    finally:
        for var in added_vars:
            os.environ.pop(var, None)

    return results
