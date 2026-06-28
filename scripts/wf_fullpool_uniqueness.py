"""ABLATION GATE (2026-06-28): factor-neutral target + label-overlap handling for the
POOLED ML signal, NET-OF-COST, $1M NAV, weekly rebalance.

Pre-registered in docs/superpowers/specs/2026-06-28-factor-neutral-pooled-ml-design.md.
This is a CLONE of scripts/wf_fullpool_netcost.py (that canonical gate is left untouched).
Identical machinery for every arm — 292-feature build_feature_library -> monthly expanding
refit -> top-40 features by train |corr| -> StandardScaler + L2 LogisticRegression -> P over
next month -> inject as all-3-books via book_scores_override -> run_v4_pipeline -> weekly
net-of-cost Sharpe over the 2022-2024 gate (2025/26 spent).

Two orthogonal knobs vary across arms:
  * target factors:  [] (demeaned) | [logvol] | [beta, logvol]   (+ matching signal neutralize)
  * fit_mode:        overlap (single fit) | subsample (h disjoint-phase models, averaged)

Primary metric: net-of-cost weekly Sharpe (gate 2022-24) + block-bootstrap 95% CI + per-year,
each arm vs arm-0 and vs the books. Falsifier: by-year corr(signal, {beta, logvol}) ~ 0 for
the neutral arms (baseline ~ -0.63..-0.70).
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
from src.signals.ml.sampling import phase_subsample_masks
from src.validation.factor_model import factor_attribution, market_factor

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, TOPK = 7, 14, 40
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE_YEARS = [2022, 2023, 2024]
ALL_YEARS = [2022, 2023, 2024, 2025, 2026]
NAV = 1_000_000.0
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}

# Pre-registered arms.
ARMS = [
    dict(name="0_baseline",       factors=[],                fit_mode="overlap",   neutralize_signal=False),
    dict(name="1_factor_neutral", factors=["beta", "logvol"], fit_mode="overlap",   neutralize_signal=True),
    dict(name="1b_vol_only",      factors=["logvol"],         fit_mode="overlap",   neutralize_signal=True),
    dict(name="2_subsample",      factors=[],                fit_mode="subsample", neutralize_signal=False),
    dict(name="3_both",           factors=["beta", "logvol"], fit_mode="subsample", neutralize_signal=True),
]


def _to_grid(df, grid):
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _xs_tanh(p):
    """P (or any score) -> directional long-short signal in [-1, 1] via XS-z then tanh."""
    z = p.sub(p.mean(axis=1), axis=0).div(p.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)
    return np.tanh(z / 2.0)


def _weekly(d):
    return d.resample("W-FRI").sum()


def _sharpe(d):
    w = _weekly(d)
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def _bootstrap_sharpe_ci(weekly_ret, n=2000, block=4, seed=0):
    """Circular block-bootstrap 95% CI of the annualized weekly Sharpe."""
    w = np.asarray(weekly_ret.dropna(), dtype=float)
    if len(w) < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(len(w) / block))
    sharpes = []
    for _ in range(n):
        starts = rng.integers(0, len(w), n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % len(w)) for s in starts])[: len(w)]
        s = w[idx]
        sd = s.std()
        sharpes.append(s.mean() / sd * math.sqrt(52) if sd > 1e-12 else 0.0)
    return (float(np.percentile(sharpes, 2.5)), float(np.percentile(sharpes, 97.5)))


def _corr_by_year(sig, factor, dates):
    """Mean cross-sectional Pearson corr(signal_row, factor_row), grouped by calendar year."""
    rows = []
    for d in dates:
        a, b = sig.loc[d], factor.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 3 and a[m].std() > 1e-9 and b[m].std() > 1e-9:
            rows.append((int(d[:4]), np.corrcoef(a[m], b[m])[0, 1]))
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["year", "c"])
    return {int(y): float(g["c"].mean()) for y, g in df.groupby("year")}


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index

    print("building feature library + factor panels ...", flush=True)
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}

    # Causal cross-sectional factor characteristics (known at t).
    beta_panel = _to_grid(rolling_beta_panel(rets, market="BTC", window=90, min_obs=60), grid)
    park = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    logvol_panel = np.log(park.clip(lower=1e-6))
    factor_panels = {"beta": beta_panel, "logvol": logvol_panel}

    # Baseline yardstick for gross IC (demeaned fwd-7d), shared across arms.
    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)

    oos_dates = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    months = pd.Series(oos_dates).groupby(pd.to_datetime(oos_dates).to_period("M")).min().tolist()
    refit_dates = [str(d)[:10] for d in months]

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan)

    def walk_forward_P(y, fit_mode):
        """Continuous monthly-refit OOS probability panel P (dates x assets)."""
        P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
        for i, r in enumerate(refit_dates):
            seg_end = refit_dates[i + 1] if i + 1 < len(refit_dates) else None
            tr = grid[grid <= r]
            tr = tr[: len(tr) - H - EMBARGO]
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
            Xsel = Xtr[sel].fillna(0.0).to_numpy()
            scaler = StandardScaler().fit(Xsel)
            Xs = scaler.transform(Xsel)

            seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
            Xseg = stack(sel, seg).fillna(0.0)
            Xseg_s = scaler.transform(Xseg.to_numpy())

            if fit_mode == "overlap":
                clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Xs, yv)
                p = clf.predict_proba(Xseg_s)[:, 1]
            else:  # subsample: one model per disjoint date-phase, averaged
                tr_date = Xtr.index.get_level_values("date")
                probs = []
                for mask in phase_subsample_masks(tr, H):
                    phase_dates = set(tr[mask.values])
                    rowsel = tr_date.isin(phase_dates)
                    yvp = yv[rowsel]
                    if rowsel.sum() < 100 or len(np.unique(yvp)) < 2:
                        continue
                    clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Xs[rowsel], yvp)
                    probs.append(clf.predict_proba(Xseg_s)[:, 1])
                if not probs:  # fall back to a single overlap fit
                    clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Xs, yv)
                    p = clf.predict_proba(Xseg_s)[:, 1]
                else:
                    p = np.mean(probs, axis=0)

            pser = pd.Series(p, index=Xseg.index)
            P.loc[seg] = pser.unstack().reindex(index=seg, columns=P.columns).values
        return P

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=NAV, participation_cap=0.10)
    print(f"running BOOKS benchmark (NAV=${NAV:,.0f}) ...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS}, **common)

    def oos(res, lo=OOS_START, hi=OOS_END):
        d = res.daily_returns.copy()
        d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(lo)) & (d.index <= pd.Timestamp(hi))]

    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty:
            return float("nan")
        t = t.copy()
        t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    db = oos(res_books)
    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])
    LATE_YEARS = [2025, 2026]  # spent holdout (prior session) — DESCRIPTIVE only, 2026 partial

    # Market-beta decomposition: split daily PnL into crypto-market beta vs idiosyncratic
    # (HAC OLS on the equal-weight market). A zero-IC arm with a positive Sharpe is a net-beta
    # artifact iff its idiosyncratic (beta-hedged) Sharpe collapses to ~0.
    mkt_ret = market_factor(rets)
    mkt_ret.index = pd.to_datetime(mkt_ret.index)

    def _mkt_decomp(daily):
        a = factor_attribution(daily.rename("y"), mkt_ret.reindex(daily.index).rename("MKT"))
        if "error" in a:
            return (float("nan"), float("nan"), float("nan"))
        return (a["betas"]["MKT"], a["idio_sharpe"], a["factor_r2"])

    books_gate = g(db, GATE_YEARS)

    print("=" * 116)
    print(f"FACTOR-NEUTRAL POOLED ML ABLATION — net-of-cost, NAV=${NAV:,.0f}, weekly | "
          f"{len(pool)} feats, top-{TOPK}, {len(refit_dates)} refits")
    print("  full(22-26) + 25-26 use ALREADY-SPENT holdout (descriptive, NOT a clean OOS gate); 2026 is partial (H1)")
    print("=" * 116)
    hdr = (f"{'arm':18} {'gate2224':>9} {'full2226':>9} {'CI(full)':>15} {'25-26':>7} "
           f"{'demIC':>7} {'matchIC':>8} | " + " ".join(f"{yr:>7}" for yr in ALL_YEARS))
    print(hdr)
    print(f"{'BOOKS':18} {books_gate:>9.3f} {g(db, ALL_YEARS):>9.3f} "
          f"[{_bootstrap_sharpe_ci(_weekly(db))[0]:>5.2f},{_bootstrap_sharpe_ci(_weekly(db))[1]:>5.2f}] "
          f"{g(db, LATE_YEARS):>7.3f} {'':>7} {'':>8} | " +
          " ".join(f"{g(db, [yr]):>7.3f}" for yr in ALL_YEARS))
    print("-" * 116)

    results = {}
    for arm in ARMS:
        arm_factors = {k: factor_panels[k] for k in arm["factors"]}
        target = factor_neutral_forward_return(rets, arm_factors, H)
        y = (target > 0).astype(float).where(target.notna())

        P = walk_forward_P(y, arm["fit_mode"])

        # gross IC vs the shared demeaned-fwd yardstick AND vs the arm's OWN (matched)
        # target — the matched yardstick avoids under-crediting the neutral arms (a
        # neutral signal is built to predict neutral returns, not demeaned returns).
        ic, ic_matched = [], []
        for d in oos_dates:
            a = P.loc[d]
            for store_, yard in ((ic, fwd_dm.loc[d]), (ic_matched, target.loc[d])):
                m = a.notna() & yard.notna()
                if m.sum() > 3:
                    store_.append(spearmanr(a[m], yard[m]).statistic)
        gross_ic = float(np.nanmean(ic))
        matched_ic = float(np.nanmean(ic_matched))

        # signal (optionally neutralized) then inject as all-3-books on OOS
        P_for_sig = cross_sectional_residualize(P, arm_factors) if (arm["neutralize_signal"] and arm_factors) else P
        ml_sig = _xs_tanh(P_for_sig)
        ml = {b: raw[b].copy() for b in _BOOKS}
        for b in _BOOKS:
            ml[b].loc[oos_dates] = ml_sig.loc[oos_dates].values

        res_ml = run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml, **common)
        dm = oos(res_ml)
        gate = g(dm, GATE_YEARS)
        full = g(dm, ALL_YEARS)
        late = g(dm, LATE_YEARS)
        ci_full = _bootstrap_sharpe_ci(_weekly(dm))

        # falsifier diagnostics: corr(signal, factor) by year on the FULL window now
        full_dates = [d for d in oos_dates if int(d[:4]) in ALL_YEARS]
        diag = {f: _corr_by_year(ml_sig, factor_panels[f], full_dates) for f in ("beta", "logvol")}

        results[arm["name"]] = dict(gate=gate, full=full, late=late, ci_full=ci_full, gross_ic=gross_ic,
                                    matched_ic=matched_ic, turn=turn(res_ml), decomp=_mkt_decomp(dm),
                                    by_year={yr: g(dm, [yr]) for yr in ALL_YEARS}, diag=diag)
        print(f"{arm['name']:18} {gate:>9.3f} {full:>9.3f} [{ci_full[0]:>5.2f},{ci_full[1]:>5.2f}] "
              f"{late:>7.3f} {gross_ic:>+7.3f} {matched_ic:>+8.3f} | " +
              " ".join(f"{g(dm, [yr]):>7.3f}" for yr in ALL_YEARS), flush=True)

    print("-" * 100)
    print(f"books turnover/rebal: {turn(res_books):.4f}")
    print("\nFALSIFIER — by-year corr(signal, factor), full window (neutral arms must be ~0; baseline ~ -0.6):")
    for name, r in results.items():
        bd = r["diag"]["beta"]; vd = r["diag"]["logvol"]
        bs = " ".join(f"{y}:{bd.get(y, float('nan')):+.2f}" for y in ALL_YEARS)
        vs = " ".join(f"{y}:{vd.get(y, float('nan')):+.2f}" for y in ALL_YEARS)
        print(f"  {name:18} beta[{bs}]  logvol[{vs}]")

    bb, bi, br = _mkt_decomp(db)
    print("\nMARKET-BETA DECOMP (full 22-26): daily strat returns regressed on equal-weight crypto market.")
    print("  A positive Sharpe with ~0 idioSharpe + high factorR2 = the PnL is net market beta, not alpha.")
    print(f"  {'BOOKS':18} mktBeta {bb:>+6.2f}  idioSharpe {bi:>+6.2f}  factorR2 {br:>4.2f}")
    for name, r in results.items():
        mb, ms, mr = r["decomp"]
        print(f"  {name:18} mktBeta {mb:>+6.2f}  idioSharpe {ms:>+6.2f}  factorR2 {mr:>4.2f}")
    print("=" * 100)
    print("READ: arm beats BOOKS gate AND falsifier~0 AND CI-lower > arm-0 AND not single-year => real.")
    print(f"      books gate = {books_gate:+.3f}.  Pre-registered expectation: likely confirmed near-null.")
    print("=" * 100)


if __name__ == "__main__":
    main()
