"""Tests for the Phase-2 feature library: coverage masks (A4) + library build (A5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.feature_pool.masks import CoverageClass, coverage_mask


# ---------------------------------------------------------------------------
# Task A4: coverage masks
# ---------------------------------------------------------------------------

def test_coverage_classes_exist():
    for c in ("full18", "btc_eth_only", "onchain_12", "book_depth_2023", "market_wide"):
        assert c in CoverageClass.ALL


def test_coverage_mask_is_notna():
    df = pd.DataFrame({"BTC": [1.0, np.nan, 3.0], "ETH": [np.nan, np.nan, 1.0]})
    assert coverage_mask(df).equals(df.notna())
