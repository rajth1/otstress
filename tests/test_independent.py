"""Required tests 3 and 4: solvers that share no code with the package."""

import math

import numpy as np
import pytest
from helpers import build, random_problem

cp = pytest.importorskip("cvxpy")


def conic_worst_cvar(c):
    """The problem of section 3 of the maths note, written out in full."""
    X, w, beta, eps, p, s = (c[k] for k in ("X", "w", "beta", "eps", "p", "scale"))
    n, d = X.shape
    a = np.abs(w)
    room = np.where(w > 0, X - c["lower"], np.where(w < 0, c["upper"] - X, 0))
    q = cp.Variable(n, nonneg=True)
    z = cp.Variable((n, d), nonneg=True)  # z = q * t
    limits = [cp.sum(q) == beta, q <= 1 / n]
    for j in range(d):
        bounded = np.isfinite(room[:, j])
        if bounded.all():
            limits.append(z[:, j] <= cp.multiply(room[:, j], q))
        # A room is infinite for a whole column or not at all.
    if p == 1:
        limits.append(cp.sum(z @ (1 / s)) <= eps)
    else:
        scaled = z @ np.diag(1 / s) / eps  # keeps the numbers near 1
        limits.append(cp.sum([cp.quad_over_lin(scaled[i], q[i]) for i in range(n)]) <= 1)
    problem = cp.Problem(cp.Maximize((q @ (-X @ w) + cp.sum(z @ a)) / beta), limits)
    if p == 1:
        problem.solve(solver=cp.HIGHS)
    else:
        problem.solve(solver=cp.CLARABEL)
    assert problem.status == "optimal"
    return problem.value


@pytest.mark.parametrize("p, tolerance", [(1, 1e-8), (2, 1e-5)])
@pytest.mark.parametrize("seed", range(4))
def test_matches_cvxpy(p, tolerance, seed):
    rng = np.random.default_rng(1000 * p + seed)
    for _ in range(8):
        c = random_problem(rng, n=int(rng.integers(1, 14)), p=p)
        value = build(c).worst(c["eps"]).cvar
        assert abs(value - conic_worst_cvar(c)) <= tolerance * max(1, abs(value))


def transport_grid_worst_cvar(X, w, beta, eps, p, scale, axes):
    """Move probability from every scenario to every grid point.

    This uses only the definitions of CVaR and of the Wasserstein distance. It
    knows nothing about tails, harmful directions or which scenarios move.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    n, g = len(X), len(grid)
    cost = ((np.abs(X[:, None] - grid[None]) / scale) ** p).sum(axis=2).ravel()
    row, col = np.arange(n * g), np.arange(n * g)
    from_scenario = coo_matrix((np.ones(n * g), (row // g, col)), shape=(n, n * g))
    to_point = coo_matrix((np.ones(n * g), (row % g, col)), shape=(g, n * g))
    # Variables: the plan, then the tail mass taken at each grid point.
    objective = np.concatenate([np.zeros(n * g), grid @ w / beta])  # minus the loss
    equal = vstack(
        [
            hstack([from_scenario, csr_matrix((n, g))]),
            csr_matrix(np.concatenate([np.zeros(n * g), np.ones(g)])),
        ]
    )
    below = vstack(
        [
            hstack([-to_point, coo_matrix(np.eye(g))]),
            csr_matrix(np.concatenate([cost / eps**p, np.zeros(g)])),
        ]
    )
    result = linprog(
        objective,
        A_ub=below.tocsr(),
        b_ub=np.append(np.zeros(g), 1.0),
        A_eq=equal.tocsr(),
        b_eq=np.append(np.full(n, 1 / n), beta),
        method="highs",
    )
    assert result.status == 0
    return -result.fun


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("eps", [0.01, 0.04])
@pytest.mark.parametrize("weights, scale", [((0.6, 0.4), (1, 1)), ((0.9, -0.5), (1, 0.5))])
def test_matches_a_full_transport_plan_on_a_grid(p, eps, weights, scale):
    X = np.array([[-0.02, 0.01], [0.03, -0.04], [-0.05, -0.01], [0.01, 0.02], [0.0, -0.03]])
    w, s, beta, bound = np.array(weights), np.array(scale, float), 0.3, 0.08
    c = dict(X=X, w=w, beta=beta, eps=eps, p=p, scale=s, lower=-bound, upper=bound)
    value = build(c).worst(eps).cvar
    step = 0.005
    # The axes contain every observed return and both bounds.
    axes = [np.linspace(-bound, bound, round(2 * bound / step) + 1)] * 2
    on_grid = transport_grid_worst_cvar(X, w, beta, eps, p, s, axes)
    if p == 1:
        # Best moves are all or nothing, so the grid contains an exact answer.
        assert math.isclose(on_grid, value, abs_tol=1e-8)
    else:
        # Rounding each move down to the grid is allowed and loses at most one
        # step per asset.
        assert value - step * np.abs(w).sum() <= on_grid <= value + 1e-8
        assert on_grid > build(c).cvar + 0.5 * (value - build(c).cvar)
