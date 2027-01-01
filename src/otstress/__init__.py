"""Stress-test a portfolio with optimal transport."""

__version__ = "0.1.0"

from .calibrate import Calibration, calibrate
from .core import Breach, StressTest, WorstCase, beta_from_confidence, compare, cvar
from .data import prepare, read_returns, read_weights
from .errors import InputError
from .report import build_report

__all__ = [
    "Breach",
    "Calibration",
    "InputError",
    "StressTest",
    "WorstCase",
    "beta_from_confidence",
    "build_report",
    "calibrate",
    "compare",
    "cvar",
    "prepare",
    "read_returns",
    "read_weights",
]
