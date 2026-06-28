"""Purged, embargoed expanding-window walk-forward splits over sorted string dates."""
from __future__ import annotations

import pandas as pd


def purged_walk_forward_folds(
    dates: list[str], n_folds: int = 5, embargo_days: int = 2,
) -> list[tuple[list[str], list[str]]]:
    """Expanding train / forward test splits with an embargo gap.

    The last ``embargo_days`` of each train block are dropped so a forward-return
    target computed on the train tail cannot peek into the test block. No shuffling.

    Parameters
    ----------
    dates:
        Sorted (or sortable) ISO date strings, e.g. ``["2022-01-01", ...]``.
    n_folds:
        Number of expanding walk-forward folds.
    embargo_days:
        Number of days to drop from the end of each train block. The resulting gap
        between the last retained train date and the first test date will be at least
        ``embargo_days + 1`` calendar days (one day for adjacency plus the embargo).

    Returns
    -------
    list of (train_dates, test_dates) tuples, each a list of ISO date strings.
    """
    ds = sorted(dates)
    n = len(ds)
    if n_folds < 1 or n < n_folds + 1:
        raise ValueError(f"need >= n_folds+1 dates; got {n} dates, {n_folds} folds")
    test_size = n // (n_folds + 1)
    folds: list[tuple[list[str], list[str]]] = []
    for k in range(1, n_folds + 1):
        test_start = k * test_size
        test_end = (k + 1) * test_size if k < n_folds else n
        test = ds[test_start:test_end]
        # Drop any train date within embargo_days of the first test date.
        cutoff = pd.Timestamp(test[0]) - pd.Timedelta(days=embargo_days)
        train = [d for d in ds[:test_start] if pd.Timestamp(d) < cutoff]
        if train and test:
            folds.append((train, test))
    return folds
