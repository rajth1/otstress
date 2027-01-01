"""Worst-case risk of a portfolio over a Wasserstein ball.

The numerical work is done in C++ (`cpp/solver.cpp`). This file checks inputs,
names things and turns the solution into scenarios. See `docs/maths.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _core
from .errors import InputError

NOT_UNIQUE_NOTE = (
    "The worst-case distribution is not always unique, especially for p = 1. "
    "Other scenarios and stock shares can give the same CVaR."
)
VOLATILITY_P1_REASON = (
    "not available for p = 1: without bounds a tiny probability can move very far, so the "
    "worst-case volatility is infinite"
)
VOLATILITY_BOUND_NOTE = (
    "The formula ignores the bounds on returns, so it is an upper bound when they bind."
)

# Columns of the scenario table that come before the symbols.
RESERVED = ("source", "probability", "in_tail", "moved")


def beta_from_confidence(confidence: float) -> float:
    """Convert 0.95 to 0.05. This is the only place where that happens."""
    if not (0 < confidence < 1):
        raise InputError("the confidence level must be between 0 and 1, for example 0.95")
    # Rounding removes the noise in 1 - 0.95 = 0.050000000000000044.
    beta = round(1 - confidence, 12)
    if beta <= 0:
        raise InputError("the confidence level is too close to 1")
    return beta


def cvar(losses, beta: float) -> float:
    """Mean of the worst `beta` of probability. Losses are positive."""
    return _core.cvar(np.asarray(losses, dtype=float).ravel(), beta)


@dataclass
class WorstCase:
    """The worst case within one radius."""

    epsilon: float
    status: str  # "nominal", "interior" or "saturated"
    cvar: float  # reached by `scenarios`
    cvar_upper_bound: float  # nothing in the ball can exceed this
    uncapped_cvar: float
    transport_cost: float  # at most epsilon ** p
    scenarios: pd.DataFrame = field(repr=False)
    contributions: pd.Series = field(repr=False)
    average_moves: pd.Series = field(repr=False)  # extra return per asset, tail average

    @property
    def bounds_bind(self) -> bool:
        """True if the bounds on returns keep the loss below the plain formula."""
        return self.uncapped_cvar - self.cvar > 1e-9 * max(1, abs(self.cvar))


@dataclass
class Breach:
    """The smallest radius at which the worst-case CVaR reaches a limit."""

    limit: float
    status: str  # "reached", "already_breached" or "unreachable"
    epsilon: float  # infinite when unreachable


class StressTest:
    """A fixed portfolio, its return history and the settings of the stress test.

    returns   one row per scenario and one column per asset, simple returns
    weights   one weight per column, negative for short positions
    beta      tail probability, 0.05 for 95% CVaR
    p         order of the Wasserstein distance, 1 or 2
    scale     "unit", "vol" (population standard deviation) or one number per asset
    lower, upper   bounds on each asset's return, one number or one per asset
    """

    def __init__(
        self, returns, weights, *, beta=0.05, p=2, scale="unit", lower=-1.0, upper=math.inf
    ):
        if isinstance(returns, pd.DataFrame):
            self.symbols = [str(c) for c in returns.columns]
            self.labels = list(returns.index)
        else:
            returns = np.asarray(returns, dtype=float)
            if returns.ndim != 2:
                raise InputError("returns must have one row per scenario and one column per asset")
            self.symbols = [f"asset_{j + 1}" for j in range(returns.shape[1])]
            self.labels = list(range(returns.shape[0]))
        clash = sorted({s for s in self.symbols if self.symbols.count(s) > 1 or s in RESERVED})
        if clash:
            raise InputError(f"symbols must be unique and not one of {RESERVED}: {clash}")
        # Copies, so that later changes to the caller's arrays have no effect.
        self.returns = np.array(returns, dtype=float, order="C")
        n, d = self.returns.shape
        if n == 0 or d == 0:
            raise InputError("the returns are empty")
        if not np.isfinite(self.returns).all():
            raise InputError("the returns contain missing or infinite values")

        if isinstance(weights, pd.Series):
            weights = weights.rename(index=str)
            if sorted(weights.index) != sorted(self.symbols):
                raise InputError("the weights and the returns have different symbols")
            weights = weights.loc[self.symbols]
        self.weights = self._per_asset(weights, "weights")
        if not np.isfinite(self.weights).all():
            raise InputError("the weights must be finite numbers")
        if not (0 < beta < 1):
            raise InputError("beta must be between 0 and 1, for example 0.05 for 95% CVaR")
        if p not in (1, 2):
            raise InputError("p must be 1 or 2")
        self.beta, self.p = float(beta), int(p)

        if isinstance(scale, str):
            if scale not in ("unit", "vol"):
                raise InputError("scale must be 'unit', 'vol' or one positive number per asset")
            self.scale_name = scale
            self.scale = np.ones(d) if scale == "unit" else self.returns.std(axis=0)
        else:
            self.scale_name = "custom"
            self.scale = self._per_asset(scale, "scale")
        bad = np.flatnonzero(~((self.scale > 0) & np.isfinite(self.scale)))
        if bad.size:
            raise InputError(
                f"the scale of {self.symbols[bad[0]]} is {self.scale[bad[0]]}. Every scale must "
                "be positive, and a stock that never moves has no volatility scale"
            )

        self.lower = self._per_asset(lower, "lower bounds")
        self.upper = self._per_asset(upper, "upper bounds")
        outside = ~((self.returns >= self.lower) & (self.returns <= self.upper))
        if outside.any():
            i, j = np.argwhere(outside)[0]
            raise InputError(
                f"{self.symbols[j]} returned {self.returns[i, j]:.4f} on {_label(self.labels[i])}, "
                f"outside its bounds [{self.lower[j]:g}, {self.upper[j]:g}]. "
                "Every observed return must lie inside the bounds"
            )
        self._solver = _core.Solver(
            self.returns, self.weights, self.scale, self.lower, self.upper, self.beta, self.p
        )

    def _per_asset(self, values, what: str) -> np.ndarray:
        d = self.returns.shape[1]
        array = np.array(values, dtype=float)
        if array.ndim == 0 and what != "weights":
            array = np.full(d, float(array))
        if array.shape != (d,):
            raise InputError(f"{what}: expected {d} values, one per asset, got {array.size}")
        return array

    # ------------------------------------------------------ the data as it is

    @property
    def losses(self) -> np.ndarray:
        return -self.returns @ self.weights

    @property
    def cvar(self) -> float:
        return self._solver.plain_cvar

    @property
    def volatility(self) -> float:
        """Population standard deviation of the loss."""
        return float(np.std(self.losses))

    @property
    def dual_norm(self) -> float:
        """Most the loss can change per unit of shift."""
        return self._solver.dual_norm

    @property
    def corner_loss(self) -> float:
        """Loss when every position hits its bound. Infinite without bounds."""
        return self._solver.corner_loss

    # ------------------------------------------------------------ worst case

    def worst(self, epsilon: float) -> WorstCase:
        """Worst-case CVaR, with a distribution that reaches it."""
        self._check_radius(epsilon)
        solution = self._solver.solve(epsilon)
        scenarios = self._scenarios(solution["q"], solution["t"])
        tail = scenarios[scenarios["in_tail"]]
        shifted = tail[self.symbols].to_numpy()
        share = tail["probability"].to_numpy() @ shifted * -self.weights / self.beta
        return WorstCase(
            epsilon=float(epsilon),
            status=solution["status"],
            cvar=solution["value"],
            cvar_upper_bound=solution["upper_bound"],
            uncapped_cvar=self._solver.uncapped_value(epsilon),
            transport_cost=solution["cost"],
            scenarios=scenarios,
            contributions=pd.Series(share, index=self.symbols, name="contribution"),
            average_moves=pd.Series(
                -np.sign(self.weights) * (solution["q"] @ solution["t"]) / self.beta + 0.0,
                index=self.symbols,
                name="average_move",
            ),
        )

    def sweep(self, radii) -> np.ndarray:
        """Worst-case CVaR at each radius."""
        radii = np.asarray(radii, dtype=float).ravel()
        for epsilon in radii:
            self._check_radius(epsilon)
        return self._solver.sweep(radii)

    def worst_volatility(self, epsilon: float) -> float | None:
        """Worst-case volatility without bounds, or None for p = 1.

        With bounds on returns this is an upper bound.
        """
        self._check_radius(epsilon)
        if self.p == 1:
            return None
        return self.volatility + epsilon * self.dual_norm

    # --------------------------------------------------- reverse stress test

    def breach(self, limit: float) -> Breach:
        """Smallest radius at which the worst-case CVaR reaches `limit`."""
        if not math.isfinite(limit):
            raise InputError("the CVaR limit must be a finite number")
        status, epsilon = self._solver.breach(limit)
        return Breach(limit=float(limit), status=status, epsilon=epsilon)

    def explain(self, worst: WorstCase) -> str:
        """Say what the radius means in terms of moves on the tail days."""
        tail = f"the tail days (the worst {100 * self.beta:.4g}% of probability)"
        moves = worst.average_moves
        moved = moves[moves != 0]
        if worst.status == "nominal" or moved.empty:
            return "Nothing moves: the data is used as it is."
        direction = "falls" if (moved < 0).all() else "rises" if (moved > 0).all() else "moves"
        size = moved.abs()
        if len(moved) == len(moves) and size.max() - size.min() <= 0.005 * size.max():
            noun = "every asset" if len(moves) > 1 else "the asset"
            text = f"On {tail}, {noun} {direction} {_points(size.mean())} further on average."
        else:
            largest = size.sort_values(ascending=False, kind="stable").index[:3]
            listed = ", ".join(f"{s} {_points(moves[s], signed=True)}" for s in largest)
            text = (
                f"On {tail}, {len(moved)} of {len(moves)} assets move. "
                f"Largest average extra moves: {listed}."
            )
        if worst.status == "saturated":
            text += " Every position is at its bound, so a larger radius changes nothing."
        elif worst.bounds_bind:
            text += " Bounds on returns limit some of the moves."
        return text

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _check_radius(epsilon: float) -> None:
        if not (math.isfinite(epsilon) and epsilon >= 0):
            raise InputError("the radius must be a finite number that is not negative")

    def _scenarios(self, q: np.ndarray, t: np.ndarray) -> pd.DataFrame:
        """One row per piece of probability. A scenario can split in two."""
        n = len(q)
        # The harmful direction is down for long and up for short positions.
        shifted = self.returns - np.sign(self.weights) * t
        shifted = np.clip(shifted, self.lower, self.upper)

        in_tail = np.flatnonzero(q > 0)
        rest = 1 / n - q
        # Rounding can leave a speck of probability behind. It is not a piece.
        outside = np.flatnonzero(rest > 1e-12 / n)
        source = np.concatenate([in_tail, outside])
        table = pd.DataFrame(
            np.concatenate([shifted[in_tail], self.returns[outside]]), columns=self.symbols
        )
        tail_flag = np.arange(len(source)) < len(in_tail)
        moved = np.zeros(len(source), dtype=bool)
        moved[: len(in_tail)] = (t[in_tail] > 0).any(axis=1)
        table.insert(0, "source", [self.labels[i] for i in source])
        table.insert(1, "probability", np.concatenate([q[in_tail], rest[outside]]))
        table.insert(2, "in_tail", tail_flag)
        table.insert(3, "moved", moved)
        order = np.lexsort((~tail_flag, source))  # by source, tail piece first
        return table.iloc[order].reset_index(drop=True)


def _label(label) -> str:
    return label.date().isoformat() if isinstance(label, pd.Timestamp) else f"row {label}"


def _points(value: float, signed: bool = False) -> str:
    return f"{100 * value:{'+' if signed else ''}.3g} percentage points"


def compare(returns, portfolios: dict, radii, *, limit: float | None = None, **settings):
    """Worst-case CVaR of several portfolios inside the same Wasserstein balls.

    Returns a table with one row per radius and one column per portfolio, and
    the breach of `limit` for each portfolio (None without a limit).
    """
    if not portfolios:
        raise InputError("there are no portfolios to compare")
    tests = {name: StressTest(returns, w, **settings) for name, w in portfolios.items()}
    radii = np.asarray(radii, dtype=float).ravel()
    table = pd.DataFrame(
        {name: test.sweep(radii) for name, test in tests.items()},
        index=pd.Index(radii, name="radius"),
    )
    breaches = None
    if limit is not None:
        breaches = {name: test.breach(limit) for name, test in tests.items()}
    return table, breaches
