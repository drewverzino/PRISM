"""Tests for the causal per-book feature partition (B1 correlation, B2 cluster+assign, B3 report).

The partition consumes ONLY feature-feature correlations on a frozen window — NEVER forward
returns. test_correlation_uses_only_window is the load-bearing lookahead-safety check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.feature_pool.recipes import RecipeSpec
from src.signals.ml.partition import (
    Partition, assign_clusters_to_books, build_partition, cluster_features,
    feature_correlation, orthogonality_report,
)


def _toy_library():
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    rng = np.random.default_rng(1)
    base = pd.DataFrame(rng.normal(size=(500, 3)), index=idx, columns=["BTC", "ETH", "SOL"])
    a = base
    b = base + rng.normal(scale=0.05, size=(500, 3))   # ~ a (collinear)
    c = pd.DataFrame(rng.normal(size=(500, 3)), index=idx, columns=["BTC", "ETH", "SOL"])
    return {"a": a, "b": b, "c": c}


def _specs():
    def mk(n, b):
        return RecipeSpec(n, b, "ts", "full18", build=lambda fs: None)
    return [mk("a", "tf"), mk("b", "tf"), mk("c", "ct"), mk("u", "xbook")]


# ---- B1: feature correlation ----

def test_correlation_is_square_symmetric_named():
    corr = feature_correlation(_toy_library(), window=("2020-01-01", "2021-12-31"))
    assert list(corr.index) == list(corr.columns) == ["a", "b", "c"]
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T, atol=1e-9)


def test_correlation_captures_collinearity():
    corr = feature_correlation(_toy_library(), window=("2020-01-01", "2021-12-31"))
    assert corr.loc["a", "b"] > 0.9
    assert abs(corr.loc["a", "c"]) < 0.3


def test_correlation_uses_only_window():
    """Rows outside the frozen window must not affect the correlation (lookahead-safety)."""
    lib = _toy_library()
    corr1 = feature_correlation(lib, window=("2020-01-01", "2021-12-31"))
    lib2 = {k: v.copy() for k, v in lib.items()}
    for v in lib2.values():
        v.loc["2022-01-01":] = 0.0
    corr2 = feature_correlation(lib2, window=("2020-01-01", "2021-12-31"))
    pd.testing.assert_frame_equal(corr1, corr2)


# ---- B2: cluster + assign ----

def test_cluster_groups_collinear():
    corr = pd.DataFrame(
        [[1.0, 0.95, 0.0, 0.0],
         [0.95, 1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]],
        index=["a", "b", "c", "u"], columns=["a", "b", "c", "u"])
    labels = cluster_features(corr, distance_threshold=0.5)
    assert labels["a"] == labels["b"]
    assert labels["a"] != labels["c"]


def test_assignment_routes_by_theory_and_shares_universal():
    corr = pd.DataFrame(np.eye(4), index=["a", "b", "c", "u"], columns=["a", "b", "c", "u"])
    part = assign_clusters_to_books(cluster_features(corr, 0.5), _specs())
    assert isinstance(part, Partition)
    assert "a" in part.allocation["tf"]
    assert "c" in part.allocation["ct"]
    assert all("u" in part.allocation[bk] for bk in ("tf", "ct", "fc"))  # universal overlap


def test_partition_is_deterministic():
    corr = pd.DataFrame(np.eye(4), index=["a", "b", "c", "u"], columns=["a", "b", "c", "u"])
    p1 = assign_clusters_to_books(cluster_features(corr, 0.5), _specs())
    p2 = assign_clusters_to_books(cluster_features(corr, 0.5), _specs())
    assert p1.allocation == p2.allocation


# ---- B3: orthogonality report + build_partition ----

def test_orthogonality_report_keys():
    corr = pd.DataFrame(
        [[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]],
        index=["a", "b", "c"], columns=["a", "b", "c"])
    alloc = {"tf": ["a", "b"], "ct": ["c"], "fc": []}
    rep = orthogonality_report(Partition(alloc, {"a": 0, "b": 0, "c": 1}), corr)
    assert "mean_within_book_abscorr" in rep and "mean_cross_book_abscorr" in rep
    assert rep["mean_within_book_abscorr"] >= rep["mean_cross_book_abscorr"]


def test_build_partition_end_to_end():
    lib = _toy_library()
    specs = [RecipeSpec("a", "tf", "ts", "full18", build=lambda fs: None),
             RecipeSpec("b", "tf", "ts", "full18", build=lambda fs: None),
             RecipeSpec("c", "ct", "ts", "full18", build=lambda fs: None)]
    part = build_partition(lib, specs, window=("2020-01-01", "2021-12-31"),
                           distance_threshold=0.5)
    assert set(part.allocation) == {"tf", "ct", "fc"}
    assert "a" in part.allocation["tf"] and "b" in part.allocation["tf"]
