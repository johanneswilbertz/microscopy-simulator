"""Shared pytest options and the per-computer time limits.

The end-to-end browser tests (tests/browser/) load the real browser version of
the app in a headless Edge or Chrome and take 10-20 minutes, so they only run
when asked for:

    .venv\\Scripts\\python -m pytest tests/browser --browser            (builds site/ first)
    .venv\\Scripts\\python -m pytest tests/browser --browser --site site  (uses an existing build)

Time limits in tests are written for a student-class laptop (the reference, computer B, Dec 2026).
On a slower computer they are widened by its slow factor: a short benchmark of the engine's kinds of
work (FFTs, a matrix product, a Python loop, a sort) against the reference's 75 ms. The factor is
never below 1, so a fast computer keeps the reference limits, and never above 3, so a real
slowdown still fails. Set MICROSCOPE_SIM_SLOW_FACTOR to override it; pytest's header shows it.
"""

import os
import time
from functools import lru_cache

import numpy as np
import pytest
import scipy.fft

REFERENCE_BENCHMARK_MS = 75.0  # best of 5 on computer B (Dec 2026)
MAX_SLOW_FACTOR = 3.0


def _benchmark_ms() -> float:
    """Best of 5 runs of a fixed mix of the engine's work (~75 ms each on the reference)."""
    rng = np.random.default_rng(0)
    plane = rng.random((512, 512)).astype(np.complex64)
    left, right = rng.random((256, 1500)), rng.random((1500, 120))
    runs_ms = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(10):
            scipy.fft.ifft2(scipy.fft.fft2(plane))
        for _ in range(6):
            left @ right
        total = 0.0
        for k in range(200_000):
            total += k * 0.5
        np.sort(rng.random(400_000))
        runs_ms.append(1000.0 * (time.perf_counter() - start))
    return min(runs_ms)


@lru_cache(maxsize=1)
def slow_factor() -> float:
    """How much slower this computer is than the reference, between 1 and MAX_SLOW_FACTOR."""
    override = os.environ.get("MICROSCOPE_SIM_SLOW_FACTOR")
    measured = float(override) if override else _benchmark_ms() / REFERENCE_BENCHMARK_MS
    return float(min(MAX_SLOW_FACTOR, max(1.0, measured)))


@pytest.fixture(scope="session")
def time_limit_s():
    """`time_limit_s(0.3)`: a limit of 0.3 s on the reference, widened by this computer's slow factor."""
    return lambda reference_s: reference_s * slow_factor()


def pytest_report_header(config):
    return f"time limits x {slow_factor():.2f} (slow factor of this computer; reference = computer B)"


def pytest_addoption(parser):
    parser.addoption("--browser", action="store_true", help="run the end-to-end browser tests (slow)")
    parser.addoption("--site", default=None, help="use this already built site/ folder instead of building one")


def pytest_configure(config):
    config.addinivalue_line("markers", "browser: end-to-end test in a headless browser (needs --browser)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--browser"):
        return
    skip = pytest.mark.skip(reason="end-to-end browser test: run with --browser")
    for item in items:
        if "browser" in item.keywords:
            item.add_marker(skip)
