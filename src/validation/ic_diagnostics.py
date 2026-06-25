"""Information-coefficient diagnostics: ICIR and regime/period/asset decomposition.

ICIR = mean(IC)/std(IC) is the signal-level measure of *consistency* — the quantity
that drives PRISM's failing dispersion gates (DSR, bootstrap lower bound). This module
is the canonical home for the cross-sectional IC primitives (promoted from
scripts/presentation/dump_stats.py) plus the regime/period/asset ICIR decompositions.

All statistics here are DESCRIPTIVE. Any selection/pruning decision they motivate must
be re-validated causally (point-in-time) before it affects trading.

Contract: callers pass DatetimeIndex-aligned frames/series (the driver normalizes).

References: Grinold & Kahn, *Active Portfolio Management*; Smirnov, *Fundamentals of
Alpha Research* S3 ("coefficients consistent across time").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

BOOK_HORIZONS: dict[str, int] = {"tf": 14, "ct": 21, "fc": 7}  # canonical Tier-1 horizons (days)
REGIME_NAMES: dict[int, str] = {0: "trending", 1: "choppy", 2: "stress"}


def forward_returns(returns_panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day log return measured from t (uses t+1..t+h); no overlap with the signal at t."""
    return returns_panel.rolling(h).sum().shift(-h)


def nw_tstat(series: np.ndarray, lags: int) -> float:
    """Newey-West (HAC) t-stat of the mean of a possibly autocorrelated series."""
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    if len(series) < 10:
        return float("nan")
    if np.std(series) < 1e-12:
        return float("nan")
    X = np.ones((len(series), 1))
    res = sm.OLS(series, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    return float(res.tvalues[0])


def cross_sectional_ic(scores: pd.DataFrame, fwd: pd.DataFrame, min_assets: int = 6) -> pd.Series:
    """Per-date Spearman rank IC across assets between scores and forward returns."""
    common_idx = scores.index.intersection(fwd.index)
    common_cols = scores.columns.intersection(fwd.columns)
    s, f = scores.loc[common_idx, common_cols], fwd.loc[common_idx, common_cols]
    out: dict = {}
    for dt in common_idx:
        a, b = s.loc[dt].values.astype(float), f.loc[dt].values.astype(float)
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() >= min_assets and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
            out[dt] = sps.spearmanr(a[mask], b[mask]).statistic
    return pd.Series(out).sort_index()


def _basic_ic_stats(ic_seg: pd.Series, lags: int) -> dict:
    """mean/std/ICIR(per-period)/NW-t/hit-rate/n for a (possibly fragmented) IC segment."""
    ic = ic_seg.dropna()
    n = int(len(ic))
    if n < 10:
        return {"mean_ic": float("nan"), "std_ic": float("nan"), "icir": float("nan"),
                "nw_tstat": float("nan"), "hit_rate": float("nan"), "n": n}
    mean_ic, std_ic = float(ic.mean()), float(ic.std(ddof=1))
    return {"mean_ic": mean_ic, "std_ic": std_ic,
            "icir": mean_ic / std_ic if std_ic > 1e-12 else float("nan"),
            "nw_tstat": nw_tstat(ic.values, lags=lags),
            "hit_rate": float((ic > 0).mean()), "n": n}


@dataclass
class ICIRStats:
    mean_ic: float
    std_ic: float
    icir_overlap: float   # mean/std on the daily (overlapping) IC series
    icir_ann: float       # annualized from the NON-overlapping subsample: (mean/std)*sqrt(365/h)
    nw_tstat: float       # Newey-West t-stat (lags=horizon) on the daily IC series
    hit_rate: float
    n: int
    horizon: int


def icir(ic_daily: pd.Series, horizon: int) -> ICIRStats:
    """ICIR battery from a daily cross-sectional IC series at the given horizon.

    The daily IC series is ~horizon-overlapping, so significance uses Newey-West(horizon),
    and the annualized ICIR is computed on a NON-overlapping subsample (every `horizon`
    days) as (mean/std)*sqrt(365/horizon). This corrects the legacy dump_stats annualization
    (daily ICIR * sqrt(365)), which overstates IR under overlap.
    """
    ic = ic_daily.dropna()
    if len(ic) < 10:
        return ICIRStats(float("nan"), float("nan"), float("nan"), float("nan"),
                         float("nan"), float("nan"), int(len(ic)), horizon)
    mean_ic, std_ic = float(ic.mean()), float(ic.std(ddof=1))
    icir_overlap = mean_ic / std_ic if std_ic > 1e-12 else float("nan")
    sub = ic.iloc[::horizon]
    if len(sub) >= 3 and sub.std(ddof=1) > 1e-12:
        icir_ann = float(sub.mean() / sub.std(ddof=1) * np.sqrt(365.0 / horizon))
    else:
        icir_ann = float("nan")
    return ICIRStats(mean_ic=mean_ic, std_ic=std_ic, icir_overlap=icir_overlap,
                     icir_ann=icir_ann, nw_tstat=nw_tstat(ic.values, lags=horizon),
                     hit_rate=float((ic > 0).mean()), n=int(len(ic)), horizon=horizon)


def ic_by_regime(ic_daily: pd.Series, rule_states: pd.Series, horizon: int) -> pd.DataFrame:
    """Split the daily IC series by rule-based regime {0,1,2} and report IC stats per regime."""
    ic = ic_daily.dropna()
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    states = states.reindex(ic.index)
    rows = {}
    for code, name in REGIME_NAMES.items():
        seg = ic[states == code]
        rows[name] = _basic_ic_stats(seg, lags=horizon)
    return pd.DataFrame(rows).T


def ic_by_period(ic_daily: pd.Series, horizon: int, freq: str = "YE") -> pd.DataFrame:
    """IC stats grouped by calendar period (default calendar year)."""
    ic = ic_daily.dropna()
    rows = {}
    for period, seg in ic.groupby(pd.Grouper(freq=freq)):
        if len(seg) == 0:
            continue
        label = str(period.year) if freq.upper().startswith("Y") else str(period.date())
        rows[label] = _basic_ic_stats(seg, lags=horizon)
    return pd.DataFrame(rows).T


def ic_decay(scores: pd.DataFrame, returns_panel: pd.DataFrame,
             horizons: tuple[int, ...] = (1, 3, 7, 14, 28), min_assets: int = 6) -> pd.Series:
    """Mean cross-sectional IC at each forward horizon (the decay curve)."""
    out = {}
    for h in horizons:
        ic = cross_sectional_ic(scores, forward_returns(returns_panel, h), min_assets=min_assets)
        out[h] = float(ic.mean()) if len(ic) else float("nan")
    return pd.Series(out)


def per_asset_ic(scores: pd.DataFrame, returns_panel: pd.DataFrame, horizon: int,
                 window: int = 63, min_obs: int = 30) -> pd.DataFrame:
    """Per-asset rolling-IC consistency: mean/std/ICIR of the rolling Spearman IC.

    DESCRIPTIVE ONLY — do not use to select assets without causal re-validation.
    """
    fwd = forward_returns(returns_panel, horizon)
    rows = {}
    for asset in scores.columns:
        if asset not in fwd.columns:
            continue
        df = pd.DataFrame({"s": scores[asset], "f": fwd[asset]}).dropna()
        if len(df) < min_obs:
            rows[asset] = {"mean_ic": float("nan"), "std_ic": float("nan"),
                           "icir": float("nan"), "n": int(len(df))}
            continue
        ics = []
        sv, fv = df["s"].values, df["f"].values
        for i in range(window, len(df) + 1):
            ws, wf = sv[i - window:i], fv[i - window:i]
            if np.std(ws) > 1e-12 and np.std(wf) > 1e-12:
                ics.append(sps.spearmanr(ws, wf).statistic)
        ics = np.asarray([x for x in ics if not np.isnan(x)], dtype=float)
        if len(ics) < 3:
            rows[asset] = {"mean_ic": float("nan"), "std_ic": float("nan"),
                           "icir": float("nan"), "n": int(len(df))}
            continue
        m, sd = float(ics.mean()), float(ics.std(ddof=1))
        rows[asset] = {"mean_ic": m, "std_ic": sd,
                       "icir": m / sd if sd > 1e-12 else float("nan"), "n": int(len(df))}
    return pd.DataFrame(rows).T


def book_ic_battery(book_scores: dict[str, pd.DataFrame], returns_panel: pd.DataFrame,
                    rule_states: pd.Series) -> dict:
    """Full per-book IC/ICIR battery at each book's natural horizon."""
    out = {}
    for book, scores in book_scores.items():
        if book not in BOOK_HORIZONS:
            raise ValueError(f"Unknown book '{book}'; expected one of {list(BOOK_HORIZONS)}")
        h = BOOK_HORIZONS[book]
        ic_daily = cross_sectional_ic(scores, forward_returns(returns_panel, h))
        st = icir(ic_daily, h)
        out[book] = {
            "icir": st.__dict__,
            "by_regime": ic_by_regime(ic_daily, rule_states, h),
            "by_year": ic_by_period(ic_daily, h, freq="YE"),
            "decay": ic_decay(scores, returns_panel),
            "per_asset": per_asset_ic(scores, returns_panel, h),
        }
    return out
