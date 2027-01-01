"""Slow, plain NumPy reference for worst-case CVaR over a Wasserstein ball.

Used only to check the C++ solver. See BRIEF.md section 5 for the maths.
p=1 pairs with the scaled L1 ground norm, p=2 with the scaled L2 ground norm.
"""

import numpy as np


def tail_masses(scores, beta):
    """Take mass beta from equally likely scenarios, largest scores first."""
    n = len(scores)
    q = np.zeros(n)
    left = beta
    for i in np.argsort(-scores, kind="stable"):
        q[i] = min(1 / n, left)
        left -= q[i]
        if left <= 1e-18:
            break
    return q


def cvar(losses, beta):
    return tail_masses(losses, beta) @ losses / beta


def dual_norm(w, scale, p):
    v = np.abs(w * scale)
    return v.max() if p == 1 else np.linalg.norm(v)


def uncapped_worst_cvar(X, w, beta, eps, p, scale):
    return cvar(-X @ w, beta) + eps * beta ** (-1 / p) * dual_norm(w, scale, p)


def _state(X, w, beta, p, scale, room, mu):
    """Best shifts at multiplier mu: (cost, primal value, CVaR of scores)."""
    a = np.abs(w)
    if p == 1:
        t = np.where(a * scale > mu, room, 0.0)
        cost = (t / scale).sum(1)
    else:
        t = np.minimum(a * scale**2 / (2 * mu), room)
        cost = ((t / scale) ** 2).sum(1)
    moved = -X @ w + t @ a
    scores = moved - mu * cost
    q = tail_masses(scores, beta)
    return q @ cost, q @ moved / beta, q @ scores / beta


def worst_cvar(X, w, beta, eps, p, scale, lower, upper):
    """Return (lower bound, upper bound) on the worst-case CVaR.

    The lower bound is attained by a feasible distribution; the upper bound
    comes from weak duality. They agree to rounding error when converged.
    Bounds in `lower` and `upper` may be infinite.
    """
    X, w, scale = np.asarray(X, float), np.asarray(w, float), np.asarray(scale, float)
    if ((X < lower) | (X > upper)).any():
        raise ValueError("a return lies outside its bounds")
    a = np.abs(w)
    if eps == 0 or not a.any():
        value = cvar(-X @ w, beta)
        return value, value
    room = np.where(w > 0, X - lower, np.where(w < 0, upper - X, 0.0))
    budget = eps**p
    unbounded = np.isinf(room).any(0)

    if not unbounded.any():
        distance = ((room / scale) ** p).sum(1)
        if budget >= tail_masses(-distance, beta) @ distance:
            corner = (-X @ w + room @ a).max()
            return corner, corner

    if p == 1:
        lo = (a * scale)[unbounded].max() if unbounded.any() else 0.0
        hi = (a * scale).max()
        if lo > 0:
            cost, value, dual = _state(X, w, beta, p, scale, room, lo)
            if cost <= budget:  # leftover budget goes to the unbounded asset
                return value + lo * (budget - cost) / beta, dual + lo * budget / beta
    else:
        lo = 0.0
        hi = np.sqrt(beta) * np.linalg.norm(a * scale) / (2 * eps) * (1 + 1e-12)

    for _ in range(300):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if _state(X, w, beta, p, scale, room, mid)[0] > budget:
            lo = mid
        else:
            hi = mid

    cost_hi, value_hi, dual_hi = _state(X, w, beta, p, scale, room, hi)
    best, bound = value_hi, dual_hi + hi * budget / beta
    if lo > 0:
        cost_lo, value_lo, dual_lo = _state(X, w, beta, p, scale, room, lo)
        bound = min(bound, dual_lo + lo * budget / beta)
        if cost_lo > cost_hi:
            theta = (budget - cost_hi) / (cost_lo - cost_hi)
            best = (1 - theta) * value_hi + theta * value_lo
    return best, bound
