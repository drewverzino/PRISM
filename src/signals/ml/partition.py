"""Causal per-book feature partition (spec §4): theory anchor + feature-correlation
clustering on a FROZEN 2020-2021 window. NO forward returns — uses only feature-feature
relationships, so it cannot leak test-period performance. Frozen across folds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

FROZEN_WINDOW = ("2020-01-01", "2021-12-31")
_UNIVERSAL_BOOKS = ("tf", "ct", "fc")


@dataclass(frozen=True)
class Partition:
    """Frozen per-book feature allocation + the cluster record.

    allocation : {"tf": [...], "ct": [...], "fc": [...]} feature-name lists (sorted).
    clusters   : {feature_name: cluster_id}.
    """
    allocation: dict[str, list[str]]
    clusters: dict[str, int]


def feature_correlation(
    library: dict[str, pd.DataFrame],
    window: tuple[str, str] = FROZEN_WINDOW,
) -> pd.DataFrame:
    """Spearman feature-feature correlation, pooled across assets over *window*.

    Each feature panel is sliced to the window and stacked long (all asset-dates), aligned on
    the shared (date, asset) index, and Spearman-correlated (rank + Pearson). NO forward
    returns enter — only feature values.
    """
    lo, hi = window
    names = list(library)
    long_cols = {n: library[n].loc[lo:hi].stack() for n in names}
    mat = pd.DataFrame(long_cols)
    corr = mat.rank().corr(method="pearson", min_periods=50)  # Spearman = Pearson on ranks
    return corr.reindex(index=names, columns=names)


def cluster_features(corr: pd.DataFrame, distance_threshold: float = 0.5) -> dict[str, int]:
    """Agglomerative clustering on distance = 1 - |corr|. Returns {feature: cluster_id}.

    distance_threshold=0.5 groups features with |corr| >= 0.5. Fixed by structure, not OOS.
    NaN correlations (a feature with no overlap on the window) are treated as distance 1.0
    (independent). A single feature is its own cluster.
    """
    names = list(corr.index)
    if len(names) == 1:
        return {names[0]: 0}
    dist = (1.0 - corr.abs()).clip(lower=0.0).fillna(1.0)  # no-overlap -> maximally distant
    arr = dist.to_numpy(copy=True)  # writable copy (a pandas .values view is read-only)
    np.fill_diagonal(arr, 0.0)
    model = AgglomerativeClustering(
        n_clusters=None, distance_threshold=distance_threshold,
        metric="precomputed", linkage="average")
    labels = model.fit_predict(arr)
    return {n: int(lbl) for n, lbl in zip(names, labels)}


def assign_clusters_to_books(clusters: dict[str, int], specs: list) -> Partition:
    """Route each cluster to its majority theory-home book; share 'xbook'/bridging clusters to all.

    A cluster's home = the most common RecipeSpec.book among its members. If that home is
    'xbook' (no non-xbook members) or the cluster spans >1 distinct non-xbook book, the cluster
    is universal and shared to all three books (the controlled overlap). Otherwise the cluster
    goes to its single home book.
    """
    book_of = {s.name: s.book for s in specs}
    members: dict[int, list[str]] = {}
    for name, cid in clusters.items():
        members.setdefault(cid, []).append(name)

    allocation = {"tf": set(), "ct": set(), "fc": set()}
    for feats in members.values():
        non_x = [book_of[f] for f in feats if book_of[f] != "xbook"]
        distinct_non_x = set(non_x)
        universal = (len(non_x) == 0) or (len(distinct_non_x) > 1)
        targets = _UNIVERSAL_BOOKS if universal else (next(iter(distinct_non_x)),)
        for f in feats:
            for bk in targets:
                allocation[bk].add(f)

    return Partition(
        allocation={bk: sorted(allocation[bk]) for bk in _UNIVERSAL_BOOKS},
        clusters=dict(clusters))


def orthogonality_report(partition: Partition, corr: pd.DataFrame) -> dict:
    """Mean |corr| within-book vs cross-book (reported, never gated).

    within = pairs sharing >= 1 book; cross = pairs that never co-occur in a book.
    """
    books = ("tf", "ct", "fc")
    alloc = partition.allocation
    within, cross = [], []
    names = list(corr.index)
    for ii, i in enumerate(names):
        for j in names[ii + 1:]:
            val = abs(float(corr.loc[i, j]))
            if pd.isna(val):
                continue
            shares = any(i in alloc[b] and j in alloc[b] for b in books)
            (within if shares else cross).append(val)
    return {
        "mean_within_book_abscorr": float(np.mean(within)) if within else float("nan"),
        "mean_cross_book_abscorr": float(np.mean(cross)) if cross else float("nan"),
        "n_within_pairs": len(within),
        "n_cross_pairs": len(cross),
    }


def build_partition(
    library: dict[str, pd.DataFrame],
    specs: list,
    window: tuple[str, str] = FROZEN_WINDOW,
    distance_threshold: float = 0.5,
) -> Partition:
    """Frozen end-to-end partition: correlation(window) -> cluster -> assign."""
    corr = feature_correlation(library, window=window)
    labels = cluster_features(corr, distance_threshold=distance_threshold)
    return assign_clusters_to_books(labels, specs)
