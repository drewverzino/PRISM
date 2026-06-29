"""OVERNIGHT INFRA (1/3) — build per-family x per-target signal panels once, persist for fast reuse.

ONE causal monthly walk-forward pass (FS 2018 for feature history; OOS 2020-present) producing, for
each family (momentum/funding_carry/vol_risk/microstructure) and each TARGET variable, a (date x asset)
signal panel. The expensive per-feature mean-per-date-IC selection is computed ONCE per fold and shared
across all targets (selection is by corr(feature, fwd_dm), target-transform-independent). Persisted to
parquet so the eval/driver can form many combine x vol-incorporation variants cheaply.

Targets (the user's "variety of target variables"):
  sign       logistic on sign(XS-demeaned fwd-7d return)            [rank baseline]
  ws         logistic on sign, sample_weight=winsorized |fwd|       [PnL-relevance]
  ridge      Ridge on winsorized XS-demeaned fwd return             [magnitude]
  rank       Ridge on per-date XS percentile-rank in [-1,1]         [robust magnitude]
  volscaled  Ridge on winsorized (fwd_dm / realized_vol)            [Sharpe-contribution]
  huber      HuberRegressor on winsorized fwd return                [robust magnitude]
  tercile    logistic top-vs-bottom XS tercile (middle dropped)     [conviction on extremes]
  signH14    logistic on sign of XS-demeaned fwd-14d return         [longer horizon]

Persists to scratchpad: auto_family_signals.parquet (long (date,asset) x "fam__target"),
auto_logrets.parquet (daily log returns), auto_volpanel.parquet (28d realized vol).
Idempotent: skip rebuild if signals parquet already exists (delete to force).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr  # noqa: F401  (kept for parity / quick checks)
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START = "2018-01-01"
OOS_START, OOS_END = "2020-01-01", "2026-06-30"
H, EMBARGO, COV_MIN, K_LIN = 7, 14, 0.50, 5
FAMS = ["momentum", "funding_carry", "vol_risk", "microstructure"]
TARGETS = ["sign", "ws", "ridge", "rank", "volscaled", "huber", "tercile", "signH14"]
SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
SIG_PARQUET = SCRATCH / "auto_family_signals.parquet"
LOGRET_PARQUET = SCRATCH / "auto_logrets.parquet"
VOL_PARQUET = SCRATCH / "auto_volpanel.parquet"


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rowcorr(rF, rY):
    a = rF.sub(rF.mean(axis=1), axis=0); b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1); den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def _winsor(panel):
    lo = panel.quantile(0.05, axis=1); hi = panel.quantile(0.95, axis=1)
    return panel.clip(lower=lo, upper=hi, axis=0)


def main() -> None:
    if SIG_PARQUET.exists():
        print(f"{SIG_PARQUET} exists — skipping rebuild (delete to force).")
        return
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index; cols = list(rets.columns)
    rets.to_parquet(LOGRET_PARQUET)

    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    fwd14 = rets.rolling(14).sum().shift(-14); fwd14_dm = fwd14.sub(fwd14.mean(axis=1), axis=0)
    vol_panel = np.expm1(rets).rolling(28, min_periods=14).std()
    vol_panel.to_parquet(VOL_PARQUET)

    # target panels (computed once)
    y_sign = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    y_signH14 = (fwd14_dm > 0).astype(float).where(fwd14_dm.notna())
    y_ret = _winsor(fwd_dm)
    y_rank = (fwd_dm.rank(axis=1, pct=True) - 0.5) * 2.0
    y_vs = _winsor(fwd_dm / vol_panel.replace(0, np.nan))
    wt_pnl = fwd_dm.abs()
    rk = fwd_dm.rank(axis=1, pct=True)
    y_terc = pd.DataFrame(np.nan, index=rk.index, columns=rk.columns)
    y_terc[rk >= 2 / 3] = 1.0
    y_terc[rk <= 1 / 3] = 0.0

    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    out = {f"{fam}__{t}": pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMS for t in TARGETS}

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def put(key, idx, vals, seg):
        out[key].loc[seg] = pd.Series(vals, index=idx).unstack().reindex(index=seg, columns=cols).values

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        if not names:
            continue
        base = stack(names, tr)
        Xseg = stack(names, seg)
        # align all targets to train rows
        def tser(panel):
            s = panel.reindex(tr).stack(); s.index = s.index.set_names(["date", "asset"]); return s
        tw = {"sign": tser(y_sign), "signH14": tser(y_signH14), "ridge": tser(y_ret),
              "rank": tser(y_rank), "volscaled": tser(y_vs), "tercile": tser(y_terc)}
        wts = tser(wt_pnl)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            v = ics.mean() if len(ics) else 0.0
            ic_mean[f] = 0.0 if not np.isfinite(v) else v
        for fam in FAMS:
            sel = sorted([f for f in families[fam] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if not sel:
                continue
            sc = StandardScaler().fit(base[sel].to_numpy())
            Xt_all = sc.transform(base[sel].to_numpy()); Xs = sc.transform(Xseg[sel].to_numpy())
            Xt_df = pd.DataFrame(Xt_all, index=base.index)
            def fit_logit(yname, weight=None, mask_nan=False):
                ys = tw[yname].reindex(base.index)
                m = ys.notna()
                Xf = Xt_df[m.values].to_numpy(); yf = ys[m].astype(int).to_numpy()
                w = None if weight is None else weight.reindex(base.index)[m.values].to_numpy()
                if w is not None:
                    w = w / (np.nanmean(w) + 1e-12)
                if len(np.unique(yf)) < 2:
                    return None
                try:
                    return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xf, yf, sample_weight=w).predict_proba(Xs)[:, 1]
                except Exception:
                    return None
            def fit_reg(yname, kind):
                ys = tw[yname].reindex(base.index); m = ys.notna()
                Xf = Xt_df[m.values].to_numpy(); yf = ys[m].to_numpy()
                try:
                    mdl = HuberRegressor(max_iter=500) if kind == "huber" else Ridge(alpha=1.0)
                    return mdl.fit(Xf, yf).predict(Xs)
                except Exception:
                    try:
                        return Ridge(alpha=1.0).fit(Xf, yf).predict(Xs)
                    except Exception:
                        return None
            jobs = {
                "sign": lambda: fit_logit("sign"),
                "ws": lambda: fit_logit("sign", weight=wts),
                "signH14": lambda: fit_logit("signH14"),
                "tercile": lambda: fit_logit("tercile"),
                "ridge": lambda: fit_reg("ridge", "ridge"),
                "rank": lambda: fit_reg("rank", "ridge"),
                "volscaled": lambda: fit_reg("volscaled", "ridge"),
                "huber": lambda: fit_reg("ridge", "huber"),  # huber model on the winsorized-return target
            }
            for t in TARGETS:
                v = jobs[t]()
                if v is not None:
                    put(f"{fam}__{t}", Xseg.index, v, seg)
        if i % 12 == 0:
            print(f"  fold {i+1}/{len(refits)} ({r})", flush=True)

    long = pd.concat({k: out[k].stack() for k in out}, axis=1)
    long.index = long.index.set_names(["date", "asset"])
    long.to_parquet(SIG_PARQUET)
    print("saved", SIG_PARQUET, "shape", long.shape, "cols", len(long.columns))


if __name__ == "__main__":
    main()
