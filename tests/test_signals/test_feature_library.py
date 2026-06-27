"""Tests for the Phase-2 feature library: coverage masks (A4) + library build (A5).

Uses the module-scoped synthetic ``fs`` fixture from tests/test_signals/conftest.py
(2022-2023 daily data: OHLCV/funding/OI/liq/LSR/mvrv/nupl/dvol). The 8 new tables are
unpopulated there, so their recipes yield all-NaN panels — the universal gates below
(bounded/causal-leak/deterministic) skip NaN cells, so they still validate every recipe
that DOES have data (price/momentum, funding, OI, liquidations, mvrv, dvol).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.signals.ml.feature_pool.library import build_feature_library, library_coverage
from src.signals.ml.feature_pool.masks import CoverageClass, coverage_mask
from src.signals.ml.feature_pool.registry import REGISTRY


# ---------------------------------------------------------------------------
# Task A4: coverage masks
# ---------------------------------------------------------------------------

def test_coverage_classes_exist():
    for c in ("full18", "btc_eth_only", "onchain_12", "book_depth_2023", "market_wide"):
        assert c in CoverageClass.ALL


def test_coverage_mask_is_notna():
    df = pd.DataFrame({"BTC": [1.0, np.nan, 3.0], "ETH": [np.nan, np.nan, 1.0]})
    assert coverage_mask(df).equals(df.notna())


# ---------------------------------------------------------------------------
# Task A5: registry + build_feature_library + universal gates
# ---------------------------------------------------------------------------

def test_registry_names_unique():
    names = [r.name for r in REGISTRY]
    assert len(names) == len(set(names)), "duplicate recipe names"


def test_registry_books_valid():
    assert all(r.book in ("tf", "ct", "fc", "xbook") for r in REGISTRY)


def test_library_panels_shape_and_columns(fs):
    lib = build_feature_library(fs)
    assert len(lib) == len(REGISTRY)
    cols = set(fs._symbols)
    for name, panel in lib.items():
        assert set(panel.columns) == cols, name
        assert panel.index.is_monotonic_increasing, name


def test_library_values_bounded(fs):
    # ts_standardize / xs_standardize both clip to [-3, 3]; reject explosions.
    lib = build_feature_library(fs)
    for name, panel in lib.items():
        arr = panel.to_numpy()
        arr = arr[~pd.isna(arr)]
        if arr.size:
            assert arr.max() <= 3.0 + 1e-6 and arr.min() >= -3.0 - 1e-6, name


def test_library_is_causal_no_future_leak(fs):
    """Truncating the FeatureStore earlier must not change a panel's earlier values.

    Build on a short window and a longer one; on their overlap (where both are non-NaN),
    values must be identical — a feature that peeks at future data would differ.
    """
    short = build_feature_library(FeatureStore(fs.store, fs._symbols, "2022-01-01", "2022-12-31"))
    long = build_feature_library(FeatureStore(fs.store, fs._symbols, "2022-01-01", "2023-12-31"))
    for name in short:
        a = short[name].loc[:"2022-12-31"]
        b = long[name].loc[:"2022-12-31"]
        common = a.index.intersection(b.index)
        aa, bb = a.loc[common], b.loc[common]
        mask = (aa.notna() & bb.notna()).to_numpy()
        if mask.any():
            assert np.allclose(aa.to_numpy()[mask], bb.to_numpy()[mask], atol=1e-9), name


def test_library_deterministic(fs):
    a = build_feature_library(fs)
    b = build_feature_library(fs)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_library_coverage_fractions_in_range(fs):
    cov = library_coverage(build_feature_library(fs))
    assert all(0.0 <= v <= 1.0 for v in cov.values())
    # The price-based seed recipes (full18, deep history) must have real coverage.
    assert cov["tsmom_14d"] > 0.0
