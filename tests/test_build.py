import pytest

from otstress import _core


def test_cpp_function_is_callable():
    assert _core.portfolio_loss([0.1, -0.2], [0.5, 0.5]) == pytest.approx(0.05)


def test_cpp_errors_reach_python():
    with pytest.raises(ValueError, match="same length"):
        _core.portfolio_loss([0.1], [0.5, 0.5])
