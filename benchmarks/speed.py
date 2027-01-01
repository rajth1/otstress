"""Time the C++ solver against the plain NumPy reference on simulated data.

    python benchmarks/speed.py

Setting up the solver is timed too, because one small solve includes it. The
last column is a full `worst` call in Python, with the scenario table.
"""

import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import reference_solver  # noqa: E402

from otstress import StressTest, _core  # noqa: E402

SIZES = [(5, 2), (277, 19), (2000, 50)]
BETA, EPS = 0.05, 0.01


def timed(function, budget=1.5, least=5):
    """Median time in milliseconds, from as many runs as fit in the budget."""
    times, start = [], time.perf_counter()
    while len(times) < least or (time.perf_counter() - start < budget and len(times) < 2000):
        before = time.perf_counter()
        function()
        times.append(1000 * (time.perf_counter() - before))
    return median(times)


def simulate(n, d):
    rng = np.random.default_rng(n)
    X = 0.01 * (rng.standard_t(5, (n, 1)) + rng.standard_t(5, (n, d))).clip(-20, 20)
    return X, np.full(d, 1 / d)


def time_solve(X, w, p):
    ones = np.ones(len(w))
    args = (X, w, ones, -ones, np.inf * ones, BETA, p)
    slow = timed(lambda: reference_solver.worst_cvar(X, w, BETA, EPS, p, ones, -1, np.inf))
    fast = timed(lambda: _core.Solver(*args).solve(EPS))
    test = StressTest(X, w, p=p)
    return slow, fast, timed(lambda: test.worst(EPS))


def main():
    print("| Scenarios | Assets | p | NumPy reference | C++ | Ratio | `worst` in Python |")
    print("|---|---|---|---|---|---|---|")
    for n, d in SIZES:
        X, w = simulate(n, d)
        for p in (1, 2):
            slow, fast, full = time_solve(X, w, p)
            print(
                f"| {n:,} | {d} | {p} | {slow:.3g} ms | {fast:.3g} ms | {slow / fast:.0f}x "
                f"| {full:.3g} ms |"
            )
    test = StressTest(X, w, p=p)
    breach = timed(lambda: test.breach(4 * test.cvar))
    sweep = timed(lambda: test.sweep(np.linspace(0, 0.05, 50)))
    losses = test.losses
    boot = timed(lambda: _core.bootstrap_cvar(losses, BETA, 2000, 13, 1))
    print(f"\n{n:,} scenarios, {d} assets, p = {p}:")
    print(f"breach search {breach:.3g} ms, 50-radius sweep {sweep:.3g} ms, ", end="")
    print(f"2,000 bootstrap resamples {boot:.3g} ms")


if __name__ == "__main__":
    main()
