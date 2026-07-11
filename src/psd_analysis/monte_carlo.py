"""
Monte Carlo simulation of exceedance rates across many independent
random-phase waveform realizations, with optional multiprocessing and a
progress bar.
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

from .waveform import synthesize_waveform, count_exceedances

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


def _init_worker(psd: np.ndarray, n_samples: int, df: float, target_rms: float) -> None:
    _worker_state["psd"] = psd
    _worker_state["n_samples"] = n_samples
    _worker_state["df"] = df
    _worker_state["target_rms"] = target_rms


def _run_one(args: tuple[float, int]) -> float:
    threshold, seed = args
    rng = np.random.default_rng(seed)
    signal = synthesize_waveform(
        _worker_state["psd"],
        _worker_state["n_samples"],
        _worker_state["df"],
        _worker_state["target_rms"],
        rng=rng,
    )
    n_exceed = count_exceedances(signal, threshold)
    return n_exceed / _worker_state["n_samples"]


def run_monte_carlo(
    psd: np.ndarray,
    n_samples: int,
    df: float,
    target_rms: float,
    threshold: float,
    n_realizations: int,
    seed: int | None = None,
    n_jobs: int = 1,
    show_progress: bool = True,
    desc: str = "Monte Carlo",
) -> np.ndarray:
    """
    Run `n_realizations` independent waveform syntheses and return the
    per-realization exceedance probability (fraction of samples with
    |signal| > threshold) as an array of length n_realizations.

    Parameters
    ----------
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
        exceedance_fractions = np.empty(n_realizations, dtype=float)
        iterator = range(n_realizations)
        if show_progress:
            iterator = tqdm(iterator, total=n_realizations, desc=desc)
        rng = None
        for i in iterator:
            rng = np.random.default_rng(child_seeds[i])
            signal = synthesize_waveform(psd, n_samples, df, target_rms, rng=rng)
            n_exceed = count_exceedances(signal, threshold)
            exceedance_fractions[i] = n_exceed / n_samples
        return exceedance_fractions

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
    exceedance_fractions = np.empty(n_realizations, dtype=float)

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
            initargs=(psd, n_samples, df, target_rms),
        ) as executor:
            futures = {executor.submit(_run_one, task): i for i, task in enumerate(tasks)}
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=n_realizations, desc=desc)
            for future in iterator:
                i = futures[future]
                exceedance_fractions[i] = future.result()
    finally:
        for var in added_vars:
            os.environ.pop(var, None)

    return exceedance_fractions
