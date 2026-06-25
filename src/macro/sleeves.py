"""Macro sleeve signals + sleeve weekly-return construction. Pure functions, no I/O.

TF: Hurst-Ooi-Pedersen multi-horizon trend (mean of sign of 1/3/12-month returns).
Carry (equity only): trailing-12m dividend yield minus 3m T-bill, causal z-scored, tanh.

All signals are computed through bar t and applied to the NEXT period's return (causal);
the lag is applied in :func:`build_sleeve_weekly_returns`.

References
----------
Hurst, Ooi, Pedersen (2017), "A Century of Evidence on Trend-Following Investing."
Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry," JFE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF_LOOKBACKS = (21, 63, 252)  # trading days ~ 1/3/12 months (FROZEN, spec §5.1)


def compute_tf_signal(close: pd.Series, lookbacks: tuple[int, ...] = TF_LOOKBACKS) -> pd.Series:
    """Average of sign(cumulative return) over ``lookbacks`` -> {-1, -1/3, 1/3, 1}.

    NaN until the longest lookback is available. Causal: value at t uses close[t-L..t].
    """
    close = close.sort_index()
    signs = [np.sign(close / close.shift(L) - 1.0) for L in lookbacks]
    tf = sum(signs) / len(lookbacks)
    return tf.rename("tf_signal")
