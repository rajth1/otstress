"""Required test 7, and the reverse stress test in general."""

import math

import numpy as np
import pytest
from helpers import build, random_problem

from otstress import InputError, StressTest


@pytest.mark.parametrize("seed", range(8))
def test_round_trip(seed):
    rng = np.random.default_rng(200 + seed)
    for _ in range(15):
        st = build(random_problem(rng))
        top = st.corner_loss if math.isfinite(st.corner_loss) else st.cvar + 1
        if top - st.cvar < 1e-9:
            continue
        for part in (0.001, 0.3, 0.9, 1.0):
            limit = st.cvar + part * (top - st.cvar)
            breach = st.breach(limit)
            assert breach.status == "reached"
            assert abs(st.worst(breach.epsilon).cvar - limit) <= 1e-9
            # It is the smallest such radius, and never below the formula.
            assert st.worst(breach.epsilon * (1 - 1e-6)).cvar < limit
            formula = st.beta ** (1 / st.p) * (limit - st.cvar) / st.dual_norm
            assert breach.epsilon >= formula * (1 - 1e-12)


def test_already_breached_and_unreachable():
    st = StressTest([[0.01], [-0.04]], [1.0], beta=0.5, lower=-0.5)
    assert st.breach(st.cvar).status == "already_breached"
    assert st.breach(0.01).epsilon == 0
    assert st.breach(0.5).status == "reached"
    beyond = st.breach(0.500001)
    assert beyond.status == "unreachable" and beyond.epsilon == math.inf


@pytest.mark.parametrize("p", [1, 2])
def test_limit_equal_to_the_largest_loss_up_to_rounding(p):
    # Every stock can lose 100%, so an equal-weight portfolio can too, even
    # though 1/d added d times may come out just below 1.
    for d in range(1, 40):
        X = np.random.default_rng(d).normal(0, 0.01, (30, d))
        st = StressTest(X, np.full(d, 1 / d), p=p)
        for limit in (1.0, np.nextafter(st.corner_loss, 2), np.nextafter(st.corner_loss, 0)):
            breach = st.breach(limit)
            assert breach.status == "reached"
            assert abs(st.worst(breach.epsilon).cvar - limit) <= 1e-9
        assert st.breach(1 + 1e-9).status == "unreachable"


def test_zero_weights():
    st = StressTest([[0.01], [-0.04]], [0.0])
    assert st.breach(0.1).status == "unreachable"
    assert st.breach(0.0).status == "already_breached"


def test_bad_limit():
    with pytest.raises(InputError, match="limit"):
        StressTest([[0.01]], [1.0]).breach(math.nan)


def test_bank_breach(bank_returns, bank_expected):
    X, w = bank_returns
    for case in bank_expected["breach"]:
        st = StressTest(X, w, beta=bank_expected["beta"], p=case["p"])
        assert abs(st.breach(case["limit"]).epsilon - case["value"]) <= 5.1e-11


def test_explanations():
    X = np.array([[0.01, 0.0], [-0.04, 0.01], [0.0, 0.02]])
    st = StressTest(X, [0.5, 0.5], beta=0.1)
    worst = st.worst(0.01)
    shift = 0.01 * 0.1**-0.5 / math.sqrt(2)
    assert worst.average_moves.tolist() == pytest.approx([-shift, -shift])
    assert "every asset falls 2.24 percentage points further" in st.explain(worst)
    assert "used as it is" in st.explain(st.worst(0))
    # For p = 1 the largest position takes the whole shift.
    st = StressTest(X, [0.7, -0.3], beta=0.1, p=1)
    assert st.worst(0.01).average_moves.tolist() == pytest.approx([-0.1, 0.0])
    assert "1 of 2 assets move" in st.explain(st.worst(0.01))
    assert "Every position is at its bound" in StressTest(X, [1, 0]).explain(
        StressTest(X, [1, 0]).worst(5)
    )
