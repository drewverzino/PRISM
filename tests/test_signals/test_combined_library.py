from __future__ import annotations

from src.signals.ml.feature_pool.library import (
    build_combined_feature_library,
    build_daily_feature_library,
    build_feature_library,
)
from src.signals.ml.feature_pool.registry import REGISTRY
from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY


def test_registries_disjoint():
    slow = {r.name for r in REGISTRY}
    fast = {r.name for r in DAILY_REGISTRY}
    assert slow & fast == set(), "slow/fast registries must have no name collisions"


def test_combined_library_is_union(fs):
    # `fs` is the module-scoped synthetic FeatureStore from tests/test_signals/conftest.py
    slow = build_feature_library(fs)
    fast = build_daily_feature_library(fs)
    combined = build_combined_feature_library(fs)
    assert set(combined) == set(slow) | set(fast)
    assert len(combined) == len(slow) + len(fast)
    # every panel is (dates x assets) with the store's symbols
    cols = set(fs._symbols)
    for name, panel in combined.items():
        assert set(panel.columns) == cols, name
