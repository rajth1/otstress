"""How often does the calibrated upper bound cover the true CVaR?

    python benchmarks/coverage_study.py normal-250 --simulations 10000

Each simulation draws a loss series from a known model, computes the nominal
90% bound and checks it against the true 95% CVaR of that model.
"""

import argparse
import json
import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from otstress import _core
from otstress.calibrate import default_block_length, upper_bound

BETA, LEVEL = 0.05, 0.9
CASES = {
    "normal-250": ("normal", 250),
    "t4-250": ("t4", 250),
    "t4-1000": ("t4", 1000),
    "garch-250": ("garch", 250),
}


def garch(rng, paths, steps, burn_in=1000):
    """h = 0.05 + 0.1 x^2 + 0.85 h, with t(5) shocks scaled to variance 1."""
    h = np.ones(paths)  # the long-run variance is 0.05 / (1 - 0.1 - 0.85) = 1
    kept = np.empty((steps, paths))
    for step in range(-burn_in, steps):
        x = np.sqrt(h) * rng.standard_t(5, paths) * math.sqrt(3 / 5)
        h = 0.05 + 0.1 * x**2 + 0.85 * h
        if step >= 0:
            kept[step] = x
    return kept.T


def draw(model, rng, paths, n):
    if model == "normal":
        return rng.standard_normal((paths, n))
    if model == "t4":
        return rng.standard_t(4, (paths, n))
    return garch(rng, paths, n)


@lru_cache
def true_cvar(model):
    if model == "normal":
        z = NormalDist().inv_cdf(1 - BETA)
        return NormalDist().pdf(z) / BETA
    if model == "t4":
        # Closed form of the t(4) quantile, then the usual formula for its CVaR.
        root = math.sqrt(4 * BETA * (1 - BETA))
        q = 2 * math.sqrt(math.cos(math.acos(root) / 3) / root - 1)
        density = 0.375 * (1 + q**2 / 4) ** -2.5
        return density * (4 + q**2) / (3 * BETA)
    # No closed form: average over a very long simulation.
    parts = [
        _core.cvar(garch(np.random.default_rng([99, k]), 20000, 200).ravel(), BETA)
        for k in range(8)
    ]
    return float(np.mean(parts))


def coverage(case, simulations, resamples=500, seed=1):
    model, n = CASES[case]
    truth = true_cvar(model)
    losses = draw(model, np.random.default_rng([seed, n]), simulations, n)
    block = default_block_length(n)
    studentised = simple = 0
    for k in range(simulations):
        bound, raw = upper_bound(losses[k], BETA, LEVEL, resamples, block, seed + k)
        studentised += bound >= truth
        # The "simple" method: the basic bootstrap bound, without dividing by
        # the standard error of each resample.
        basic = 2 * raw["sample_cvar"] - np.quantile(raw["cvar"], 1 - LEVEL)
        simple += basic >= truth
    rate = studentised / simulations
    return {
        "case": case,
        "simulations": simulations,
        "resamples": resamples,
        "true_cvar": truth,
        "simple_bootstrap": simple / simulations,
        "this_method": rate,
        "standard_error": math.sqrt(rate * (1 - rate) / simulations),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--simulations", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(coverage(args.case, args.simulations)))
