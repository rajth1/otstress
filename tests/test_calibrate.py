import math
import sys
from pathlib import Path

import numpy as np
import pytest

from otstress import InputError, StressTest, _core, calibrate
from otstress.calibrate import default_block_length

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))


def estimate(losses, beta):
    """CVaR and standard error, straight from section 7 of the maths note."""
    n = len(losses)
    worst_first = np.sort(losses)[::-1]
    size = n * beta
    k = math.floor(size + 1e-9)
    c = (worst_first[:k].sum() + (size - k) * worst_first[min(k, n - 1)]) / size
    excess = np.maximum(losses - worst_first[k], 0)
    return c, math.sqrt(excess.var() / n) / beta


@pytest.mark.parametrize("n, beta", [(100, 0.05), (277, 0.05), (60, 0.33)])
def test_bootstrap_matches_numpy(n, beta):
    losses = np.random.default_rng(n).standard_t(4, n).round(1)  # with ties
    out = _core.bootstrap_cvar(losses, beta, 200, 6, 42)
    c, se = estimate(losses, beta)
    assert out["sample_cvar"] == pytest.approx(c, rel=1e-12)
    assert out["sample_cvar"] == pytest.approx(_core.cvar(losses, beta), rel=1e-12)
    assert out["sample_se"] == pytest.approx(se, rel=1e-10)
    expected = []
    for days in _core.bootstrap_days(n, 200, 6, 42):
        c_b, se_b = estimate(losses[days], beta)
        if se_b > 1e-12:
            expected.append((c_b - c) / se_b)
    np.testing.assert_allclose(out["statistic"], expected, rtol=1e-8, atol=1e-10)
    assert out["discarded"] == 200 - len(expected)


def test_blocks_are_geometric_and_circular():
    n, mean_block = 50, 4
    days = np.array(_core.bootstrap_days(n, 4000, mean_block, 7))
    assert days.min() == 0 and days.max() == n - 1
    follows = (days[:, 1:] == (days[:, :-1] + 1) % n).mean()
    expected = 1 - (1 - 1 / n) / mean_block  # a new block can also start there
    assert follows == pytest.approx(expected, abs=0.005)
    np.testing.assert_allclose(np.bincount(days.ravel()) / days.size, 1 / n, rtol=0.1)
    assert ((days[:, :-1] == n - 1) & (days[:, 1:] == 0)).any()


def test_same_seed_gives_the_same_days_on_every_platform():
    assert _core.bootstrap_days(1000, 1, 3, 1)[0][:6] == [133, 451, 350, 351, 352, 569]


def test_radius_reaches_the_bound():
    rng = np.random.default_rng(0)
    st = StressTest(rng.normal(0, 0.01, (250, 3)), [0.5, 0.3, 0.2])
    found = calibrate(st)
    assert found.cvar_upper > found.cvar == pytest.approx(st.cvar)
    assert st.worst(found.epsilon).cvar == pytest.approx(found.cvar_upper, abs=1e-9)
    assert calibrate(st) == found
    assert calibrate(st, seed=2).epsilon != found.epsilon
    assert calibrate(st, level=0.95).epsilon > found.epsilon
    assert [default_block_length(n) for n in (1, 250, 277, 1000)] == [1, 6, 7, 10]


def test_calibration_stops_when_the_tail_has_no_variation():
    flat = StressTest([[0.0]] * 99 + [[-0.01]], [1.0], beta=0.005)
    with pytest.raises(InputError, match="cannot be calibrated"):
        calibrate(flat)


# Coverage at a nominal 90% from an earlier, smaller study, and its simulations.
TABLE = {
    "normal-250": (0.836, 0.887, 700),
    "t4-250": (0.773, 0.857, 700),
    "t4-1000": (0.852, 0.904, 250),
    "garch-250": (0.606, 0.689, 700),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", TABLE)
def test_coverage_table(case):
    from coverage_study import coverage

    result = coverage(case, simulations=3000)
    *table, simulations = TABLE[case]
    for found, expected in zip((result["simple_bootstrap"], result["this_method"]), table):
        variance = expected * (1 - expected) * (1 / simulations + 1 / result["simulations"])
        assert abs(found - expected) <= 3 * math.sqrt(variance)
