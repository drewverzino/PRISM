"""Tests for autoresearch evaluate_portfolio.py — Sortino, portfolio_score, veto gates."""
from __future__ import annotations

import numpy as np
import pytest


def test_annualized_sortino_basic():
    """Positive mean with some negative returns should yield positive Sortino."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    rng = np.random.default_rng(42)
    # Mean positive, some negative values
    returns = np.array([0.02, -0.01, 0.03, -0.005, 0.015, 0.01, -0.008, 0.025])
    result = _annualized_sortino(returns)
    assert result > 0.0, f"Expected positive Sortino for positive-mean series, got {result}"


def test_annualized_sortino_no_downside():
    """When there are no negative returns, Sortino should be very large (99.0)."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    returns = np.array([0.01, 0.02, 0.03, 0.005, 0.015])
    result = _annualized_sortino(returns)
    assert result == 99.0, f"Expected 99.0 for all-positive returns, got {result}"


def test_annualized_sortino_all_negative():
    """All negative returns with negative mean should yield negative Sortino."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    returns = np.array([-0.01, -0.02, -0.03, -0.005, -0.015, -0.01, -0.008, -0.025])
    result = _annualized_sortino(returns)
    assert result < 0.0, f"Expected negative Sortino for all-negative series, got {result}"


def test_portfolio_score_basic():
    """Verify geometric mean formula for known inputs."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    sharpe = 1.0
    sortino = 1.5
    calmar = 0.8
    cpcv_pct = 0.80  # 80% positive paths

    result = _portfolio_score(sharpe, sortino, calmar, cpcv_pct)

    expected_risk_quality = (sharpe * sortino * calmar) ** (1.0 / 3.0)
    expected = expected_risk_quality * cpcv_pct

    assert abs(result - expected) < 1e-9, (
        f"Expected portfolio_score={expected:.6f}, got {result:.6f}"
    )
    assert result > 0.0


def test_portfolio_score_zero_calmar():
    """portfolio_score returns 0.0 when calmar=0."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    result = _portfolio_score(sharpe=1.0, sortino=1.5, calmar=0.0, cpcv_pct=0.80)
    assert result == 0.0, f"Expected 0.0 for calmar=0, got {result}"


def test_portfolio_score_negative_sharpe():
    """portfolio_score returns 0.0 when sharpe<0."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    result = _portfolio_score(sharpe=-0.5, sortino=1.5, calmar=0.8, cpcv_pct=0.80)
    assert result == 0.0, f"Expected 0.0 for negative sharpe, got {result}"


def test_veto_gates():
    """check_veto_gates flags PBO>=0.30, negative book IC, max_dd<-0.40, etc."""
    from autoresearch.evaluate_portfolio import check_veto_gates

    # All-pass case
    flags = check_veto_gates(
        pbo=0.25,
        book_ics={"tfl": 0.05, "tfs": 0.03, "ctl": 0.04, "cts": 0.02},
        avg_corr=0.10,
        realized_vol=0.15,
        max_dd=-0.25,
    )
    assert flags == [], f"Expected no flags for clean inputs, got {flags}"

    # PBO >= 0.30 should flag
    flags = check_veto_gates(
        pbo=0.35,
        book_ics={"tfl": 0.05},
        avg_corr=0.10,
        realized_vol=0.15,
        max_dd=-0.25,
    )
    assert any("PBO_EXCEEDS_THRESHOLD" in f for f in flags), (
        f"Expected PBO flag, got {flags}"
    )

    # Negative book IC should flag
    flags = check_veto_gates(
        pbo=0.20,
        book_ics={"tfl": -0.02, "tfs": 0.03},
        avg_corr=0.10,
        realized_vol=0.15,
        max_dd=-0.25,
    )
    assert any("NEGATIVE_BOOK_IC" in f for f in flags), (
        f"Expected NEGATIVE_BOOK_IC flag, got {flags}"
    )

    # max_dd < -0.40 should flag
    flags = check_veto_gates(
        pbo=0.20,
        book_ics={"tfl": 0.05},
        avg_corr=0.10,
        realized_vol=0.15,
        max_dd=-0.45,
    )
    assert any("MAX_DD_EXCEEDS_FLOOR" in f for f in flags), (
        f"Expected MAX_DD flag, got {flags}"
    )

    # avg_corr >= 0.20 should flag
    flags = check_veto_gates(
        pbo=0.20,
        book_ics={"tfl": 0.05},
        avg_corr=0.25,
        realized_vol=0.15,
        max_dd=-0.25,
    )
    assert any("AVG_CORR_EXCEEDS_CAP" in f for f in flags), (
        f"Expected AVG_CORR flag, got {flags}"
    )

    # realized_vol out of range should flag
    flags = check_veto_gates(
        pbo=0.20,
        book_ics={"tfl": 0.05},
        avg_corr=0.10,
        realized_vol=0.05,
        max_dd=-0.25,
    )
    assert any("VOL_OUT_OF_RANGE" in f for f in flags), (
        f"Expected VOL_OUT_OF_RANGE flag, got {flags}"
    )
