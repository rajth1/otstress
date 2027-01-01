"""Required tests 1, 2, 5 and 6 of the solver."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import reference_solver
from helpers import build, check_output, random_problem

from otstress import InputError, StressTest, beta_from_confidence, cvar

GOLDEN = json.loads((Path(__file__).parent / "golden_cases.json").read_text())


@pytest.mark.parametrize("case", GOLDEN["cases"])
def test_golden_cases(case):
    lower = [-math.inf if v is None else v for v in case["lower"]]
    upper = [math.inf if v is None else v for v in case["upper"]]
    st = StressTest(
        GOLDEN["returns"],
        case["weights"],
        beta=case["beta"],
        p=case["p"],
        scale=case["scale"],
        lower=lower,
        upper=upper,
    )
    worst = st.worst(case["eps"])
    assert abs(st.cvar - case["nominal_cvar"]) <= 1e-10
    assert abs(worst.uncapped_cvar - case["uncapped_worst_cvar"]) <= 1e-10
    assert abs(worst.cvar - case["worst_cvar"]) <= 1e-10


def test_all_golden_cases_are_present():
    assert len(GOLDEN["cases"]) == 144


@pytest.mark.parametrize("seed", range(20))
def test_matches_the_numpy_reference_and_its_own_output(seed):
    rng = np.random.default_rng(seed)
    statuses = set()
    for _ in range(50):
        c = random_problem(rng)
        st = build(c)
        worst = st.worst(c["eps"])
        statuses.add(worst.status)
        low, high = reference_solver.worst_cvar(
            c["X"], c["w"], c["beta"], c["eps"], c["p"], c["scale"], c["lower"], c["upper"]
        )
        assert abs(worst.cvar - low) <= 1e-10 * max(abs(low), 1e-3)
        assert abs(worst.cvar_upper_bound - high) <= 1e-10 * max(abs(high), 1e-3)
        args = (c[k] for k in ("X", "w", "beta", "eps", "p", "scale", "lower", "upper"))
        check_output(worst.scenarios, *args, worst.cvar, worst.contributions, st.labels)
    assert {"interior", "saturated"} <= statuses


@pytest.mark.parametrize("p", [1, 2])
def test_properties(p):
    rng = np.random.default_rng(100 + p)
    for _ in range(100):
        c = random_problem(rng, p=p)
        st = build(c)
        slack = 1e-12 * max(1, abs(st.corner_loss) if math.isfinite(st.corner_loss) else 1)
        assert st.worst(0).cvar == pytest.approx(st.cvar, abs=1e-15)
        radii = np.concatenate([[0], np.geomspace(1e-5, 2, 25)])
        values = st.sweep(radii)
        assert (np.diff(values) >= -slack).all()
        formula = st.cvar + radii * c["beta"] ** (-1 / p) * st.dual_norm
        assert (values <= formula + slack).all()
        # Tighter bounds never raise the result.
        tight = dict(
            c, lower=(c["lower"] + c["X"].min(0)) / 2, upper=(c["upper"] + c["X"].max(0)) / 2
        )
        assert (build(tight).sweep(radii) <= values + slack).all()


@pytest.mark.parametrize("p", [1, 2])
def test_uncapped_formula_is_reached_without_bounds(p):
    rng = np.random.default_rng(p)
    for _ in range(50):
        c = random_problem(rng, p=p) | {"lower": -math.inf, "upper": math.inf}
        worst = build(c).worst(c["eps"])
        assert worst.cvar == pytest.approx(worst.uncapped_cvar, rel=1e-11, abs=1e-13)


def test_worst_volatility_is_reached_by_an_explicit_shift():
    rng = np.random.default_rng(5)
    for _ in range(50):
        c = random_problem(rng, n=20, p=2) | {"lower": -math.inf, "upper": math.inf}
        c["w"][0] = 0.7  # the formula is reached only if the loss varies
        st, eps, s = build(c), c["eps"], c["scale"]
        # Unit direction that raises the loss fastest, in the scaled L2 norm.
        direction = -c["w"] * s**2 / st.dual_norm
        size = eps * (st.losses - st.losses.mean()) / st.volatility
        moved = c["X"] + size[:, None] * direction
        cost = np.mean((((moved - c["X"]) / s) ** 2).sum(axis=1))
        assert math.sqrt(cost) == pytest.approx(eps, rel=1e-12)
        assert np.std(-moved @ c["w"]) == pytest.approx(st.worst_volatility(eps), rel=1e-12)


def test_volatility_is_not_available_for_p1():
    assert StressTest([[0.01], [-0.01]], [1.0], p=1).worst_volatility(0.1) is None


def test_fractional_tail():
    losses = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert cvar(losses, 0.3) == pytest.approx((5 * 0.2 + 4 * 0.1) / 0.3)
    assert cvar(losses, 0.01) == pytest.approx(5, rel=1e-15)
    assert cvar(np.arange(1000.0), 0.05) == pytest.approx(np.arange(950, 1000).mean())
    assert beta_from_confidence(0.95) == 0.05


def test_zero_weights_do_nothing():
    worst = StressTest([[0.01, 0.02], [-0.01, 0.0]], [0.0, 0.0]).worst(0.5)
    assert worst.cvar == 0 and worst.status == "nominal"


def test_scenarios_keep_dates_and_weights_match_by_name():
    days = pd.to_datetime(["2026-01-01", "2026-01-02"])
    returns = pd.DataFrame({"A": [0.01, -0.02], "B": [0.0, 0.03]}, index=days)
    st = StressTest(returns, pd.Series({"B": 0.3, "A": 0.7}), beta=0.25)
    assert st.weights.tolist() == [0.7, 0.3]
    table = st.worst(0.01).scenarios
    assert set(table["source"]) == set(days)
    assert list(table.columns) == ["source", "probability", "in_tail", "moved", "A", "B"]


def test_later_changes_to_the_input_have_no_effect():
    X = np.array([[0.01], [-0.02]])
    st = StressTest(X, [1.0])
    before = st.worst(0.01).cvar
    X[:] = 0.5
    assert st.worst(0.01).cvar == before


def test_real_data(index, bank_returns, bank_expected):
    X, w = bank_returns
    expected = bank_expected
    for case in expected["worst_cvar"]:
        st = StressTest(X, w, beta=expected["beta"], p=case["p"], scale=case["scale"])
        assert abs(st.worst(case["eps"]).cvar - case["value"]) <= 5.1e-11
    assert abs(st.cvar - expected["cvar"]) <= 5.1e-11
    assert abs(st.volatility - expected["volatility"]) <= 5.1e-11
    for case in expected["worst_volatility"]:
        value = StressTest(X, w, p=2).worst_volatility(case["eps"])
        assert abs(value - case["value"]) <= 5.1e-11


def test_index_values(index):
    st95, st99 = (StressTest(index.returns, [1.0], beta=b) for b in (0.05, 0.01))
    assert abs(st95.volatility - 0.0142766492) <= 5.1e-11
    assert abs(st95.cvar - 0.0297212556) <= 5.1e-11
    assert abs(st99.cvar - 0.0474512195) <= 5.1e-11


GOOD = [[0.01, 0.02], [-0.15, 0.0]]


@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        (([0.1, 0.2], [1]), {}, "one row per scenario"),
        (([[math.nan, 0.1]], [1, 1]), {}, "missing or infinite"),
        ((np.empty((0, 2)), [1, 1]), {}, "empty"),
        ((GOOD, [1]), {}, "expected 2 values"),
        ((GOOD, 1.0), {}, "expected 2 values"),
        ((GOOD, [1, math.inf]), {}, "finite"),
        ((GOOD, [1, 1]), {"beta": 0}, "beta"),
        ((GOOD, [1, 1]), {"beta": 1}, "beta"),
        ((GOOD, [1, 1]), {"beta": math.nan}, "beta"),
        ((GOOD, [1, 1]), {"p": 3}, "p must be"),
        ((GOOD, [1, 1]), {"scale": "std"}, "scale must be"),
        ((GOOD, [1, 1]), {"scale": [1, 0]}, "positive"),
        (([[0.01, 0.1], [0.01, 0.0]], [1, 1]), {"scale": "vol"}, "never moves"),
        ((GOOD, [1, 1]), {"lower": -0.1}, "outside its bounds"),
        ((GOOD, [1, 1]), {"upper": 0.01}, "outside its bounds"),
        ((GOOD, [1, 1]), {"lower": math.nan}, "outside its bounds"),
    ],
)
def test_bad_settings(args, kwargs, message):
    with pytest.raises(InputError, match=message):
        StressTest(*args, **kwargs)


@pytest.mark.parametrize("epsilon", [-0.1, math.nan, math.inf])
def test_bad_radius(epsilon):
    with pytest.raises(InputError, match="radius"):
        StressTest(GOOD, [1, 1]).worst(epsilon)
