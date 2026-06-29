"""OPTION A — PnL-aligned target: does it stop the model SHORTING the high-vol winners?

Diagnosis (audited): the sign target treats all 18 names equally -> the model optimizes "most names
right" (rank-IC>0) but learns a cross-sectional LOW-VOL tilt (signal*vol corr ~= -0.65 EVERY year) ->
inverse-vol sizing shorts the rockets -> negative PnL. This script tests whether a PnL-ALIGNED target
fixes the ordering. Same causal WF / families / top-K-by-mean-per-date-IC selection; only the TARGET
(and model) changes.

Three signals, compared on the SAME folds:
  sign         : baseline — logistic on sign(XS-demeaned fwd-7d return)
  ridge_return : Ridge on the WINSORIZED XS-demeaned fwd-7d return (magnitude-aware; per-date clip to
                 [q05,q95] so the unpredictable rockets don't dominate the LS fit)
  weighted_sign: logistic on sign, sample_weight = winsorized |fwd-7d return| (PnL-relevance weighting)

DECISIVE CHEAP CHECK (no pipeline): vol-tilt = mean per-date corr(combined signal, realized vol),
per year. If a PnL-aligned target moves it from ~-0.65 toward 0/positive, it addressed the root cause
-> earns the net-of-cost gate. If it stays ~-0.65, the target didn't help (the lever is SIZING, not
target). Also reports gross rank-IC (sanity). GROSS != net — net-of-cost vs books is a later step.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, COV_MIN, K_LIN = 7, 14, 0.50, 5
OOS_START, OOS_END = "2021-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2021, 2022, 2023, 2024, 2025, 2026]
# families to combine (drop onchain_macro = XS-null; microstructure kept LINEAR here to isolate the
# TARGET effect cleanly — the tree is a separate lever already measured).
COMBINE_FAMS = ["momentum", "funding_carry", "vol_risk", "microstructure"]
SIGNALS = ["sign", "ridge_return", "weighted_sign"]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _rowcorr(rF, rY):
    a = rF.sub(rF.mean(axis=1), axis=0); b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1); den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def _xs_z(P):
    return P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index; cols = list(rets.columns)
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y_sign = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    # per-date winsorized target (clip cross-sectionally to [q05,q95]) for magnitude-aware fits
    lo = fwd_dm.quantile(0.05, axis=1); hi = fwd_dm.quantile(0.95, axis=1)
    fwd_w = fwd_dm.clip(lower=lo, upper=hi, axis=0)
    # realized vol panel (28d std of simple returns) for the vol-tilt diagnostic
    vol_panel = np.expm1(rets).rolling(28, min_periods=14).std()

    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    # per-family score panels, one set per signal type
    P = {sig: {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in COMBINE_FAMS} for sig in SIGNALS}

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        if not names:
            continue
        # align train targets
        ys = y_sign.reindex(tr).stack(); ys.index = ys.index.set_names(["date", "asset"])
        yw = fwd_w.reindex(tr).stack(); yw.index = yw.index.set_names(["date", "asset"])
        Jbase = stack(names, tr)
        J = Jbase.join(ys.rename("ysign"), how="inner").join(yw.rename("yret"))
        J = J.dropna(subset=["ysign", "yret"])
        Xall = J[names]; Xseg = stack(names, seg)
        yv_sign = J["ysign"].astype(int).to_numpy()
        yv_ret = J["yret"].to_numpy()
        wt = np.abs(yv_ret); wt = wt / (wt.mean() + 1e-12)  # PnL-relevance sample weights (mean 1)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            v = ics.mean() if len(ics) else 0.0
            ic_mean[f] = 0.0 if not np.isfinite(v) else v
        for fam in COMBINE_FAMS:
            sel = sorted([f for f in families[fam] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if not sel:
                continue
            sc = StandardScaler().fit(Xall[sel].to_numpy())
            Xt = sc.transform(Xall[sel].to_numpy()); Xs = sc.transform(Xseg[sel].to_numpy())
            # sign
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xt, yv_sign)
            P["sign"][fam].loc[seg] = (pd.Series(clf.predict_proba(Xs)[:, 1], index=Xseg.index)
                                       .unstack().reindex(index=seg, columns=cols).values)
            # ridge on winsorized return (magnitude-aware)
            rg = Ridge(alpha=1.0).fit(Xt, yv_ret)
            P["ridge_return"][fam].loc[seg] = (pd.Series(rg.predict(Xs), index=Xseg.index)
                                               .unstack().reindex(index=seg, columns=cols).values)
            # weighted sign (PnL-relevance sample weights)
            clw = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xt, yv_sign, sample_weight=wt)
            P["weighted_sign"][fam].loc[seg] = (pd.Series(clw.predict_proba(Xs)[:, 1], index=Xseg.index)
                                                .unstack().reindex(index=seg, columns=cols).values)

    def combine(panels):
        layers = np.stack([_xs_z(panels[fam]).reindex(index=grid, columns=cols).values for fam in COMBINE_FAMS])
        with np.errstate(invalid="ignore"):
            return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    def vol_tilt(sig, dates):
        # mean per-date cross-sectional corr(signal, vol)
        cs = []
        for d in dates:
            a, b = sig.loc[d], vol_panel.loc[d] if d in vol_panel.index else None
            if b is None: continue
            m = a.notna() & b.notna()
            if m.sum() > 3 and a[m].nunique() > 2 and b[m].nunique() > 2:
                cs.append(spearmanr(a[m], b[m]).statistic)
        return float(np.nanmean(cs)) if cs else float("nan")

    def gic(sig, dates):
        s = sig.reindex(dates).stack()
        if s.empty: return float("nan")
        s.index = s.index.set_names(["date", "asset"])
        return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))

    gdates = oos[pd.Series(oos).str[:4].isin([str(yy) for yy in GATE]).values]
    combos = {sig: combine(P[sig]) for sig in SIGNALS}

    print("=" * 100)
    print("OPTION A — PnL-aligned target: vol-tilt diagnostic + gross rank-IC (4-family linear combine)")
    print("=" * 100)
    print("VOL-TILT  corr(signal, realized-vol) per year  [target: move from ~-0.65 toward 0/positive]")
    print(f"{'signal':14} {'whole':>7} {'gate':>7} | " + " ".join(f"{yr:>6}" for yr in ALL_Y))
    for sig in SIGNALS:
        per = {yr: vol_tilt(combos[sig], grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
        print(f"{sig:14} {vol_tilt(combos[sig], oos):>7.3f} {vol_tilt(combos[sig], gdates):>7.3f} | "
              + " ".join(f"{per[yr]:>6.2f}" for yr in ALL_Y))
    print("\nGROSS rank-IC (sanity — should stay ~positive)")
    print(f"{'signal':14} {'whole':>7} {'gate':>7} | " + " ".join(f"{yr:>6}" for yr in ALL_Y))
    for sig in SIGNALS:
        per = {yr: gic(combos[sig], grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
        print(f"{sig:14} {gic(combos[sig], oos):>7.3f} {gic(combos[sig], gdates):>7.3f} | "
              + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y))
    print("=" * 100)
    print("READ: did ridge_return / weighted_sign shrink the low-vol tilt vs sign? If yes -> run the")
    print("net-of-cost cvx gate on it. If the tilt stays ~-0.65 -> the target is not the lever; sizing is.")
    print("=" * 100)


if __name__ == "__main__":
    main()
