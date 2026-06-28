"""TRIPLE-BARRIER target (2026-06-28, user request): direct, cross-sectional, COST-AWARE
triple-barrier label on the daily timeframe, fed to the pooled ML model, net-of-cost at $1M weekly.

For each (t, asset) the label walks the forward path of *demeaned* (market-neutral) daily returns
and records whether the cumulative path first reaches +B (out-perform), -B (under-perform), or the
h-day vertical, where B = max(k * sigma_rel * sqrt(h), round_trip_cost). The cost floor bakes
"only call a move tradeable if it clears cost" into the target itself — the one lever in this thread
that attacks the cost wall at the LABEL level. y=1 (out-perform) / 0 (under-perform). Causal: sigma
is trailing; the forward path is a training label only (purged by h+embargo in the walk-forward).

PRIOR (be honest): triple-barrier as a meta-label was AUC~0.50 and as a direct XS target HALVED the
IC. Low prior. This is a measurement of whether the cost-aware barrier changes that.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.costs import DEFAULT_COST_BPS
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from src.signals.ml.neutralize import (
    cross_sectional_residualize,
    factor_neutral_forward_return,
    rolling_beta_panel,
)

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
EMBARGO, TOPK = 14, 40
K_BARRIER = 1.0
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE_YEARS = [2022, 2023, 2024]
ALL_YEARS = [2022, 2023, 2024, 2025, 2026]
NAV = 1_000_000.0
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _xs_tanh(p):
    z = p.sub(p.mean(axis=1), axis=0).div(p.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)
    return np.tanh(z / 2.0)


def _weekly(d):
    return d.resample("W-FRI").sum()


def _sharpe(d):
    w = _weekly(d)
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def _bootstrap_ci(weekly_ret, n=2000, block=4, seed=0):
    w = np.asarray(weekly_ret.dropna(), dtype=float)
    if len(w) < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(w) / block))
    sh = []
    for _ in range(n):
        starts = rng.integers(0, len(w), nb)
        idx = np.concatenate([(np.arange(s, s + block) % len(w)) for s in starts])[: len(w)]
        s = w[idx]
        sh.append(s.mean() / s.std() * math.sqrt(52) if s.std() > 1e-12 else 0.0)
    return (float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5)))


def triple_barrier_xs_target(rets, vol, cost_vec, h, k=K_BARRIER):
    """Direct cross-sectional cost-aware triple-barrier label (1=out-perform, 0=under-perform).

    Path = cumulative DEMEANED daily return over t+1..t+h; barrier B = max(k*sigma_rel*sqrt(h),
    round_trip_cost). First touch of +B -> 1, -B -> 0; vertical timeout -> sign of final path.
    """
    rel = rets.sub(rets.mean(axis=1), axis=0)
    R, V = rel.to_numpy(), vol.to_numpy()
    T, N = R.shape
    Y = np.full((T, N), np.nan)
    sqrt_h = math.sqrt(h)
    for i in range(T - h - 1):
        for j in range(N):
            v = V[i, j]
            if not np.isfinite(v) or v <= 0:
                continue
            path = R[i + 1: i + 1 + h, j]
            if np.isnan(path).any():
                continue
            barrier = max(k * v * sqrt_h, cost_vec[j])
            cum = np.cumsum(path)
            lab = None
            for c in cum:
                if c >= barrier:
                    lab = 1.0
                    break
                if c <= -barrier:
                    lab = 0.0
                    break
            Y[i, j] = lab if lab is not None else (1.0 if cum[-1] > 0 else 0.0)
    return pd.DataFrame(Y, index=rets.index, columns=rets.columns)


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index

    print("building pool + factor panels ...", flush=True)
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    beta = _to_grid(rolling_beta_panel(rets, market="BTC", window=90, min_obs=60), grid)
    logvol = np.log(_to_grid(fs.parkinson_vol_panel(window=21), grid).clip(lower=1e-6))
    factors = {"beta": beta, "logvol": logvol}

    # relative-return vol for the barrier scale (trailing, causal)
    rel = rets.sub(rets.mean(axis=1), axis=0)
    rel_vol = rel.rolling(28, min_periods=14).std()
    cost_vec = np.array([DEFAULT_COST_BPS.get(a, 0.005) for a in SYMBOLS])

    fwd7 = rets.rolling(7).sum().shift(-7)
    fwd7_dm = fwd7.sub(fwd7.mean(axis=1), axis=0)  # shared IC yardstick (what we trade weekly)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    oos_dates = list(oos)
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan)

    def walk_forward_P(y, h):
        P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
        for i, r in enumerate(refits):
            seg_end = refits[i + 1] if i + 1 < len(refits) else None
            tr = grid[grid <= r]
            tr = tr[: len(tr) - h - EMBARGO]
            if len(tr) < 250:
                continue
            names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
            ytr = y.reindex(tr).stack()
            ytr.index = ytr.index.set_names(["date", "asset"])
            Xtr = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
            yv = Xtr["y"].astype(int).to_numpy()
            if len(np.unique(yv)) < 2:
                continue
            Xa = Xtr[names].fillna(0.0).to_numpy()
            corr = np.array([abs(np.corrcoef(Xa[:, j], yv)[0, 1]) if np.std(Xa[:, j]) > 1e-9 else 0.0
                             for j in range(len(names))])
            sel = [names[j] for j in np.argsort(-corr)[:TOPK]]
            sc = StandardScaler().fit(Xtr[sel].fillna(0.0).to_numpy())
            clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(
                sc.transform(Xtr[sel].fillna(0.0).to_numpy()), yv)
            seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
            Xs = stack(sel, seg).fillna(0.0)
            p = pd.Series(clf.predict_proba(sc.transform(Xs.to_numpy()))[:, 1], index=Xs.index)
            P.loc[seg] = p.unstack().reindex(index=seg, columns=P.columns).values
        return P

    def gross_ic(P):
        ic = []
        for d in oos_dates:
            a, b = P.loc[d], fwd7_dm.loc[d]
            m = a.notna() & b.notna()
            if m.sum() > 3:
                ic.append(spearmanr(a[m], b[m]).statistic)
        return float(np.nanmean(ic))

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=NAV, participation_cap=0.10)
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    print(f"books benchmark (NAV=${NAV:,.0f}) ...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS}, **common)

    def oosret(res):
        d = res.daily_returns.copy()
        d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(OOS_START)) & (d.index <= pd.Timestamp(OOS_END))]

    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty:
            return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    db = oosret(res_books)
    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])

    print("=" * 110)
    print(f"COST-AWARE TRIPLE-BARRIER target -> pooled ML, net-of-cost, NAV=${NAV:,.0f}, weekly | k={K_BARRIER}")
    print("=" * 110)
    print(f"{'arm':22} {'gate2224':>9} {'full2226':>9} {'CI(full)':>15} {'grossIC':>8} {'turn':>6} | "
          + " ".join(f"{y:>6}" for y in ALL_YEARS))
    print(f"{'BOOKS':22} {g(db, GATE_YEARS):>9.3f} {g(db, ALL_YEARS):>9.3f} {'':>15} {'':>8} {turn(res_books):>6.3f} | "
          + " ".join(f"{g(db, [y]):>6.2f}" for y in ALL_YEARS))
    print("-" * 110)

    # baseline (demeaned fwd-7d) for reference, plus the TB horizon sweep (raw + neutralized signal)
    arms = [("baseline_dm_h7", None, False)]
    for h in (3, 5, 10):
        arms.append((f"tb_h{h}", h, False))
    arms.append(("tb_h5_neutral", 5, True))

    for name, h, neutral in arms:
        if h is None:
            y = (fwd7_dm > 0).astype(float).where(fwd7_dm.notna())
            P = walk_forward_P(y, 7)
        else:
            y = triple_barrier_xs_target(rets, rel_vol, cost_vec, h)
            P = walk_forward_P(y, h)
        gic = gross_ic(P)
        P_sig = cross_sectional_residualize(P, factors) if neutral else P
        ml_sig = _xs_tanh(P_sig)
        ml = {b: raw[b].copy() for b in _BOOKS}
        for b in _BOOKS:
            ml[b].loc[oos] = ml_sig.loc[oos].values
        res = run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml, **common)
        dm = oosret(res)
        ci = _bootstrap_ci(_weekly(dm))
        print(f"{name:22} {g(dm, GATE_YEARS):>9.3f} {g(dm, ALL_YEARS):>9.3f} [{ci[0]:>5.2f},{ci[1]:>5.2f}] "
              f"{gic:>+8.3f} {turn(res):>6.3f} | " + " ".join(f"{g(dm, [y]):>6.2f}" for y in ALL_YEARS), flush=True)

    print("=" * 110)
    print("READ: TB beats BOOKS net-of-cost AND grossIC clearly > baseline => the cost-aware label adds")
    print("      tradeable signal. Else (prior): triple-barrier re-labels but adds no edge — ship the books.")
    print("=" * 110)


if __name__ == "__main__":
    main()
