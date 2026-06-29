"""Stack causal feature panels + demeaned next-day target into a pooled design matrix."""
from __future__ import annotations

import pandas as pd

from src.signals.ml.target import demeaned_forward_return, vol_scaled_demeaned_forward_return


def build_pooled_dataset(
    library: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    h: int = 1,
    target: str = "demeaned",
    vol_panel: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Pooled (date, asset) design matrix X and forward-return target y.

    Feature value at date t (complete-day-t statistic) is aligned to the demeaned
    return over t..t+h. Rows with a NaN target are dropped; feature NaNs are kept
    (tree models handle them; the linear path fills/flags downstream).

    Parameters
    ----------
    library:
        Mapping of feature name to panel DataFrame of shape (dates x assets).
    returns_panel:
        Log returns panel of shape (dates x assets). Used to compute the
        h-day forward return target.
    h:
        Forecast horizon in days. Default 1 (next-day return).
    target:
        Target construction method. ``"demeaned"`` (default) uses
        ``demeaned_forward_return``; ``"vol_scaled"`` uses
        ``vol_scaled_demeaned_forward_return`` and requires ``vol_panel``.
        Unknown values raise ``ValueError``.
    vol_panel:
        Volatility panel of shape (dates x assets), required when
        ``target="vol_scaled"``. Ignored otherwise.

    Returns
    -------
    X : pd.DataFrame
        Design matrix indexed by MultiIndex[(date, asset)] with one column per
        feature in ``library``.
    y : pd.Series
        Cross-sectionally demeaned h-day forward return (optionally vol-scaled),
        aligned to X's index. Rows with NaN target (e.g. the last h dates) are
        excluded.

    Raises
    ------
    ValueError
        If ``target="vol_scaled"`` and ``vol_panel`` is None, or if ``target``
        is not one of the supported values.
    """
    feat_cols: dict[str, pd.Series] = {}
    for name, panel in library.items():
        stacked = panel.stack()  # MultiIndex (date, asset); pandas 3.0 — no dropna arg
        stacked.index.names = ["date", "asset"]
        feat_cols[name] = stacked

    X = pd.DataFrame(feat_cols)
    X.index.names = ["date", "asset"]

    if target == "demeaned":
        target_panel = demeaned_forward_return(returns_panel, h)
    elif target == "vol_scaled":
        if vol_panel is None:
            raise ValueError("target='vol_scaled' requires vol_panel")
        target_panel = vol_scaled_demeaned_forward_return(returns_panel, vol_panel, h)
    else:
        raise ValueError(f"unknown target {target!r}")

    y = target_panel.stack()  # pandas 3.0: NaN columns are dropped by default
    y.index.names = ["date", "asset"]
    y = y.rename("y")

    # Inner join on the common (date, asset) pairs; then drop rows where y is NaN
    # (last h dates have no forward return)
    joined = X.join(y, how="inner")
    joined = joined[joined["y"].notna()]
    return joined.drop(columns=["y"]), joined["y"]
