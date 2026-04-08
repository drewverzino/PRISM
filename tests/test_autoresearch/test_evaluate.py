"""Tests for autoresearch evaluate.py changes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_book_ic_horizons_defined():
    """BOOK_IC_HORIZONS dict exists with correct values.

    S17-0: TF horizon updated 5d→14d. Empirical IC decay shows peak at 14d
    (+0.038) vs 5d (+0.003). Natural horizon for trend-following signals is
    aligned with the weekly rebalance cadence (~2 trading weeks).
    """
    from autoresearch.evaluate import BOOK_IC_HORIZONS
    assert BOOK_IC_HORIZONS == {"tf": 14, "ct": 21, "fc": 7}


def test_correlation_penalty():
    """Correlation penalty is 0.3, not 0.5."""
    from autoresearch.evaluate import CORR_PENALTY
    assert CORR_PENALTY == 0.3


def test_compute_book_ic_accepts_horizon():
    """_compute_book_ic accepts a horizon parameter."""
    from autoresearch.evaluate import _compute_book_ic
    import inspect
    sig = inspect.signature(_compute_book_ic)
    assert "horizon" in sig.parameters
