"""Random problems, and checks that use only the output of a solve."""

import math

import numpy as np

from otstress import StressTest


def random_problem(rng, n=None, d=None, p=None):
    """A problem with a mix of awkward cases: shorts, ties, zero weights, infinite bounds."""
    n = n or int(rng.choice([1, 2, 7, 20, 53]))
    d = d or int(rng.integers(1, 6))
    X = rng.normal(0, 0.03, (n, d)).clip(-0.5, 0.5)
    if rng.random() < 0.3:
        X = X.round(2)  # creates ties
    w = rng.normal(0, 1, d)  # short positions
    if rng.random() < 0.3:
        w[rng.integers(d)] = 0
    if rng.random() < 0.3:
        w = np.sign(w) * 0.25  # equal weights
    scale = np.ones(d) if rng.random() < 0.4 else rng.uniform(0.2, 3, d)
    room = rng.choice([0.0, 0.01, 0.2])
    lower = np.where(rng.random(d) < 0.25, -np.inf, X.min(axis=0) - room * rng.random(d))
    upper = np.where(rng.random(d) < 0.25, np.inf, X.max(axis=0) + room * rng.random(d))
    return {
        "X": X,
        "w": w,
        "beta": float(rng.choice([0.01, 0.05, 0.1, 0.37, 0.5, 0.93])),
        "eps": float(10 ** rng.uniform(-4, 0)),
        "p": p or int(rng.integers(1, 3)),
        "scale": scale,
        "lower": lower,
        "upper": upper,
    }


def build(c) -> StressTest:
    return StressTest(
        c["X"],
        c["w"],
        beta=c["beta"],
        p=c["p"],
        scale=c["scale"],
        lower=c["lower"],
        upper=c["upper"],
    )


def weighted_cvar(losses, probabilities, beta):
    """CVaR of a discrete distribution, written without using the package."""
    total = left = beta
    value = 0.0
    for loss, probability in sorted(zip(losses, probabilities), reverse=True):
        mass = min(probability, left)
        value += mass * loss
        left -= mass
        if left <= 0:
            break
    assert left <= 1e-12
    return value / total


def check_output(table, X, w, beta, eps, p, scale, lower, upper, value, contributions, labels):
    """Recompute everything from the scenario table and the original returns."""
    symbols = list(contributions.index)
    Y = table[symbols].to_numpy(float)
    mass = table["probability"].to_numpy(float)
    row_of = {label: i for i, label in enumerate(labels)}
    source = np.array([row_of[s] for s in table["source"]])

    assert (mass > 0).all()
    assert math.isclose(math.fsum(mass), 1, abs_tol=1e-12)
    per_source = np.bincount(source, weights=mass, minlength=len(X))
    np.testing.assert_allclose(per_source, 1 / len(X), atol=1e-12)

    assert (Y >= lower).all() and (Y <= upper).all()
    shift = np.abs(Y - X[source]) / scale
    cost = mass @ (shift**p).sum(axis=1)
    # Subtracting returns loses a few digits relative to the returns themselves.
    assert cost <= eps**p * (1 + 1e-9) + 1e-15
    assert (shift[~table["moved"].to_numpy(bool)] == 0).all()

    assert abs(weighted_cvar(-Y @ w, mass, beta) - value) <= 1e-9 * max(1, abs(value))
    assert abs(contributions.sum() - value) <= 1e-9 * max(1, abs(value))
    in_tail = table["in_tail"].to_numpy(bool)
    assert math.isclose(mass[in_tail].sum(), beta, rel_tol=1e-9)
    by_hand = mass[in_tail] @ Y[in_tail] * -w / beta
    np.testing.assert_allclose(contributions.to_numpy(), by_hand, atol=1e-12)
