# tests/test_signals/test_registry_daily.py
from __future__ import annotations

import pandas as pd

from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY


def test_daily_registry_names_unique_and_tagged():
    names = [r.name for r in DAILY_REGISTRY]
    assert len(names) == len(set(names)), "duplicate daily recipe names"
    assert all(r.book == "daily" for r in DAILY_REGISTRY)
    assert all(r.kind in ("ts", "xs") for r in DAILY_REGISTRY)
    # both a TS and an XS variant exist for a representative intraday column
    assert "id_realized_skew_ts" in names and "id_realized_skew_xs" in names


def test_daily_registry_builds_named_columns():
    # Each recipe.build returns a (dates x assets) frame keyed by the spec name.
    from src.signals.ml.feature_pool.registry_daily import _INTRADAY_COLS
    assert "realized_skew" in _INTRADAY_COLS and "oi_intraday_change" in _INTRADAY_COLS
