"""Tests for deribit_options.py feature computation functions (Step 0D).

These tests cover the computation logic only — no live API calls.
All tests use synthetic chain DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.fetchers.deribit_options import (
    compute_call_put_volume,
    compute_gex,
    compute_iv_skew_25d,
    compute_pc_oi_ratio,
    compute_term_structure,
)


# ---------------------------------------------------------------------------
# Helper: synthetic chain DataFrame
# ---------------------------------------------------------------------------

def _make_chain(
    n_calls: int = 5,
    n_puts: int = 5,
    dte: int = 10,
    call_oi: float = 1000.0,
    put_oi: float = 800.0,
    call_vol: float = 500.0,
    put_vol: float = 300.0,
    spot: float = 80_000.0,
    call_gamma: float = 0.000001,
    put_gamma: float = 0.000001,
    call_iv: float = 0.60,
    put_iv: float = 0.70,
    call_delta: float = 0.25,
    put_delta: float = -0.25,
) -> pd.DataFrame:
    """Minimal synthetic options chain for unit testing."""
    rows = []
    for i in range(n_calls):
        rows.append({
            "instrument_name": f"BTC-01JAN26-{80000 + i*1000}-C",
            "option_type": "call",
            "dte": dte,
            "expiry_date": "2026-01-01",
            "open_interest": call_oi / n_calls,
            "volume": call_vol / n_calls,
            "gamma": call_gamma,
            "delta": call_delta + i * 0.02,
            "mid_iv": call_iv + i * 0.01,
            "bid_iv": call_iv - 0.02,
            "ask_iv": call_iv + 0.02,
            "underlying_price": spot,
        })
    for i in range(n_puts):
        rows.append({
            "instrument_name": f"BTC-01JAN26-{80000 + i*1000}-P",
            "option_type": "put",
            "dte": dte,
            "expiry_date": "2026-01-01",
            "open_interest": put_oi / n_puts,
            "volume": put_vol / n_puts,
            "gamma": put_gamma,
            "delta": put_delta - i * 0.02,
            "mid_iv": put_iv + i * 0.01,
            "bid_iv": put_iv - 0.02,
            "ask_iv": put_iv + 0.02,
            "underlying_price": spot,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# compute_gex tests
# ---------------------------------------------------------------------------

def test_gex_negative_when_put_oi_dominates():
    """When put OI > call OI, GEX should be negative (dealers net short gamma)."""
    chain = _make_chain(call_oi=500.0, put_oi=1500.0, spot=80_000.0)
    gex = compute_gex(chain, spot_price=80_000.0)
    assert gex < 0, f"Expected negative GEX when put OI > call OI, got {gex}"


def test_gex_positive_when_call_oi_dominates():
    """When call OI > put OI, GEX should be positive (dealers net long gamma — dampening)."""
    chain = _make_chain(call_oi=2000.0, put_oi=200.0, spot=80_000.0)
    gex = compute_gex(chain, spot_price=80_000.0)
    assert gex > 0, f"Expected positive GEX when call OI > put OI, got {gex}"


def test_gex_normalised_by_market_cap():
    """GEX normalised by market cap should be smaller than raw GEX."""
    chain = _make_chain(spot=80_000.0)
    gex_raw = compute_gex(chain, spot_price=80_000.0, btc_market_cap=None)
    market_cap = 80_000.0 * 19_600_000  # approximate BTC supply
    gex_normalised = compute_gex(chain, spot_price=80_000.0, btc_market_cap=market_cap)
    assert abs(gex_normalised) < abs(gex_raw)


def test_gex_empty_chain_returns_nan():
    assert np.isnan(compute_gex(pd.DataFrame(), spot_price=80_000.0))


def test_gex_missing_columns_returns_nan():
    chain = pd.DataFrame({"instrument_name": ["BTC-P"]})
    assert np.isnan(compute_gex(chain, spot_price=80_000.0))


# ---------------------------------------------------------------------------
# compute_iv_skew_25d tests
# ---------------------------------------------------------------------------

def test_skew_positive_when_put_iv_exceeds_call():
    """Put IV > call IV → positive raw → negated z-score → contrarian long ✓"""
    chain = _make_chain(put_iv=0.80, call_iv=0.50, dte=10, call_oi=5000.0, put_oi=5000.0)
    skew = compute_iv_skew_25d(chain, min_oi_usd=1.0)  # low threshold for test
    assert skew > 0, f"Expected positive skew (put IV > call IV), got {skew}"


def test_skew_negative_when_call_iv_exceeds_put():
    """Call IV > put IV → negative raw (call premium over put is unusual)."""
    chain = _make_chain(put_iv=0.50, call_iv=0.80, dte=10, call_oi=5000.0, put_oi=5000.0)
    skew = compute_iv_skew_25d(chain, min_oi_usd=1.0)
    assert skew < 0


def test_skew_nan_when_liquidity_below_threshold():
    """When OI is too low, return NaN (not 0.0)."""
    chain = _make_chain(call_oi=1.0, put_oi=1.0, dte=10, spot=80_000.0)
    # Default min_oi_usd = $1M; OI is tiny (1 contract × $80K = $80K)
    skew = compute_iv_skew_25d(chain, min_oi_usd=1_000_000.0)
    assert np.isnan(skew), f"Expected NaN for illiquid chain, got {skew}"


def test_skew_nan_when_dte_below_7():
    """Options with DTE < 7 should be excluded."""
    chain = _make_chain(dte=3, call_oi=10_000.0, put_oi=10_000.0)
    skew = compute_iv_skew_25d(chain, min_oi_usd=1.0)
    assert np.isnan(skew), "Expected NaN when all options have DTE < 7"


def test_skew_nan_for_empty_chain():
    assert np.isnan(compute_iv_skew_25d(pd.DataFrame()))


# ---------------------------------------------------------------------------
# compute_pc_oi_ratio tests
# ---------------------------------------------------------------------------

def test_pc_ratio_greater_than_one_when_puts_dominate():
    chain = _make_chain(call_oi=500.0, put_oi=1500.0, dte=10)
    ratio = compute_pc_oi_ratio(chain)
    assert ratio > 1.0


def test_pc_ratio_less_than_one_when_calls_dominate():
    chain = _make_chain(call_oi=2000.0, put_oi=500.0, dte=10)
    ratio = compute_pc_oi_ratio(chain)
    assert ratio < 1.0


def test_pc_ratio_nan_when_call_oi_zero():
    chain = _make_chain(call_oi=0.0, put_oi=1000.0, dte=10)
    ratio = compute_pc_oi_ratio(chain)
    assert np.isnan(ratio)


def test_pc_ratio_nan_for_empty_chain():
    assert np.isnan(compute_pc_oi_ratio(pd.DataFrame()))


def test_pc_ratio_excludes_sub_7_dte():
    chain_near = _make_chain(call_oi=2000.0, put_oi=200.0, dte=3)
    chain_far = _make_chain(call_oi=100.0, put_oi=1800.0, dte=20)
    combined = pd.concat([chain_near, chain_far], ignore_index=True)
    # After excluding dte < 7, only far chain remains → puts dominate → ratio > 1
    ratio = compute_pc_oi_ratio(combined)
    assert ratio > 1.0, "Near-term (dte<7) should be excluded from P/C ratio"


# ---------------------------------------------------------------------------
# compute_term_structure tests
# ---------------------------------------------------------------------------

def test_term_structure_nan_when_bucket_empty():
    """When the near bucket is empty, return NaN."""
    far_chain = _make_chain(dte=75, call_oi=50_000.0, put_oi=50_000.0, spot=80_000.0)
    result = compute_term_structure(far_chain, near_dte=(7, 14), far_dte=(60, 90),
                                    min_oi_usd=1.0)
    assert np.isnan(result), "Should be NaN when near bucket has no options"


def test_term_structure_negative_when_near_iv_below_far():
    """Normal term structure (near IV < far IV) → negative raw → positive FC signal ✓"""
    near_chain = _make_chain(dte=10, call_iv=0.50, put_iv=0.50, call_oi=10_000.0,
                              put_oi=10_000.0, spot=80_000.0)
    far_chain = _make_chain(dte=70, call_iv=0.70, put_iv=0.70, call_oi=10_000.0,
                             put_oi=10_000.0, spot=80_000.0)
    combined = pd.concat([near_chain, far_chain], ignore_index=True)
    result = compute_term_structure(combined, min_oi_usd=1.0)
    assert result < 0, f"Normal term structure should be negative, got {result}"


def test_term_structure_nan_when_oi_below_threshold():
    near_chain = _make_chain(dte=10, call_oi=1.0, put_oi=1.0, spot=80_000.0)
    far_chain = _make_chain(dte=70, call_oi=1.0, put_oi=1.0, spot=80_000.0)
    combined = pd.concat([near_chain, far_chain], ignore_index=True)
    result = compute_term_structure(combined, min_oi_usd=10_000_000.0)
    assert np.isnan(result), "Should be NaN when OI below threshold"


# ---------------------------------------------------------------------------
# compute_call_put_volume tests
# ---------------------------------------------------------------------------

def test_call_put_volume_positive_when_call_dominant():
    chain = _make_chain(call_vol=800.0, put_vol=200.0)
    result = compute_call_put_volume(chain)
    assert result > 0


def test_call_put_volume_negative_when_put_dominant():
    chain = _make_chain(call_vol=200.0, put_vol=800.0)
    result = compute_call_put_volume(chain)
    assert result < 0


def test_call_put_volume_in_range():
    chain = _make_chain(call_vol=600.0, put_vol=400.0)
    result = compute_call_put_volume(chain)
    assert -1.0 <= result <= 1.0


def test_call_put_volume_nan_when_zero_volume():
    chain = _make_chain(call_vol=0.0, put_vol=0.0)
    result = compute_call_put_volume(chain)
    assert np.isnan(result)


# ---------------------------------------------------------------------------
# NaN propagation — non-BTC/ETH assets
# ---------------------------------------------------------------------------

def test_all_functions_return_nan_not_zero_for_empty_chain():
    """Verify NaN (not 0.0) for empty chain — critical for graceful degradation.

    IC weighting treats NaN as missing (drops the feature weight to zero and
    renormalises). It treats 0.0 as a valid signal. Using 0.0 here would
    contaminate the IC estimate for assets with no options market.
    """
    empty = pd.DataFrame()
    assert np.isnan(compute_gex(empty, 80_000.0))
    assert np.isnan(compute_iv_skew_25d(empty))
    assert np.isnan(compute_pc_oi_ratio(empty))
    assert np.isnan(compute_term_structure(empty))
    assert np.isnan(compute_call_put_volume(empty))
