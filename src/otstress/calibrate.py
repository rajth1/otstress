"""Suggest a radius that covers sampling error in this portfolio's CVaR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core
from .core import StressTest
from .errors import InputError

MAX_DISCARDED = 0.05

# Measured with benchmarks/coverage_study.py: 10,000 simulations each, 500 resamples.
LIMITATION = (
    "This radius is approximate and tends to be too small. At a nominal 90% level, for 95% CVaR "
    "and 250 observations, the bound behind it covered the true CVaR in 89% of simulations with "
    "normal returns, 85% with fat tails and 70% with volatility clusters. It is for a fixed "
    "portfolio and is not valid after choosing weights on the same data."
)


@dataclass
class Calibration:
    """A suggested radius. Read it together with `LIMITATION`."""

    epsilon: float
    status: str  # as for a breach: "reached", "already_breached" or "unreachable"
    cvar: float
    cvar_upper: float  # the approximate upper bound U
    standard_error: float
    level: float  # nominal, not achieved
    resamples: int
    discarded: int
    mean_block: int
    seed: int


def default_block_length(n: int) -> int:
    return max(1, round(n ** (1 / 3)))


def upper_bound(losses, beta: float, level: float, resamples: int, mean_block: float, seed: int):
    """Approximate upper confidence bound for the CVaR of a loss series.

    Returns the bound and the raw bootstrap output.
    """
    result = _core.bootstrap_cvar(losses, beta, resamples, mean_block, seed)
    if result["sample_se"] == 0:
        raise InputError(
            "the radius cannot be calibrated: too few different losses in the tail. Use more "
            "scenarios or a lower confidence level"
        )
    if result["discarded"] > MAX_DISCARDED * resamples:
        raise InputError(
            f"the radius cannot be calibrated: {result['discarded']} of {resamples} resamples "
            "have no variation in the tail. Use more scenarios or a lower confidence level"
        )
    c, se = result["sample_cvar"], result["sample_se"]
    bound = max(c, c - float(np.quantile(result["statistic"], 1 - level)) * se)
    return bound, result


def calibrate(
    test: StressTest,
    *,
    level: float = 0.9,
    resamples: int = 2000,
    mean_block: int | None = None,
    seed: int = 1,
) -> Calibration:
    """Radius whose worst-case CVaR equals an upper bound on the true CVaR.

    The bound under-covers, see `LIMITATION`. It is for a fixed portfolio, and
    not valid for weights chosen on the same data.
    """
    if not (0 < level < 1):
        raise InputError("the calibration level must be between 0 and 1, for example 0.9")
    if resamples < 100:
        raise InputError("at least 100 resamples are needed")
    if not (0 <= seed < 2**64):
        raise InputError("the seed must be a whole number from 0 to 2^64 - 1")
    losses = test.losses
    block = default_block_length(len(losses)) if mean_block is None else mean_block
    if block < 1:
        raise InputError("the mean block length must be at least 1")
    bound, result = upper_bound(losses, test.beta, level, resamples, block, seed)
    breach = test.breach(bound)
    return Calibration(
        epsilon=breach.epsilon,
        status=breach.status,
        cvar=result["sample_cvar"],
        cvar_upper=bound,
        standard_error=result["sample_se"],
        level=level,
        resamples=resamples,
        discarded=result["discarded"],
        mean_block=block,
        seed=seed,
    )
