"""Stress-test a portfolio with optimal transport."""

from .calibrate import Calibration, calibrate
from .core import Breach, StressTest, WorstCase, beta_from_confidence, compare, cvar
from .data import prepare, read_returns, read_weights
from .errors import InputError

__version__ = "0.1.0"

__all__ = [
    "Breach",
    "Calibration",
    "InputError",
    "StressTest",
    "WorstCase",
    "beta_from_confidence",
    "calibrate",
    "compare",
    "cvar",
    "prepare",
    "read_returns",
    "read_weights",
]
