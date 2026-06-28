"""FULL-POOL run (user request): generate the entire multi-horizon feature pool across EVERY data
family, feed ALL of it into both a regularized LINEAR model (L1 + L2 logistic) and a NONLINEAR
model (XGBoost), evaluate walk-forward OOS.

Only 21 of the documented 378 features are wired; the rest are prose specs. Rather than hand-
transcribe 270 entries (leakage-prone), this generates the pool's substance programmatically:
each base series x {xs_z(level), ts_z(level), momentum@horizons x {xs_z, ts_z}}. All transforms
are causal (rolling/expanding with min_periods, contemporaneous cross-section, no full-sample
scaling — model scalers fit per train fold). Target = sign(cross-sectionally demeaned fwd-7d ret).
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
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H = 7
FOLDS = [("2021-12-31","2022-01-01","2022-12-31"),
         ("2022-12-31","2023-01-01","2023-12-31"),
         ("2023-12-31","2024-01-01","2024-12-31")]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _xs_z(x):  # contemporaneous cross-sectional z (causal: only time-t data)
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


def _ts_z(x, w):  # rolling past-window z (causal)
    mp = max(10, w // 3)
    return (x - x.rolling(w, min_periods=mp).mean()) / (x.rolling(w, min_periods=mp).std() + 1e-9)


def build_pool(fs, grid):
    """Programmatic full pool across every data family at many horizons. Returns {name: panel}."""
    def acc_panel(accessor, col=None):
        data = {}
        for s in SYMBOLS:
            try:
                out = getattr(fs, accessor)(s)
                data[s] = (out[col] if (col and hasattr(out, "columns")) else out)
            except Exception:
                pass
        return _to_grid(pd.DataFrame(data), grid) if data else None

    price = _to_grid(fs.price_panel(), grid)
    park = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    funding = _to_grid(fs.funding_rate_panel(), grid)
    oi = _to_grid(fs.open_interest_panel(), grid)
    exch_in = acc_panel("exchange_flow", "flow_in_usd"); exch_out = acc_panel("exchange_flow", "flow_out_usd")
    macro = fs.crypto_macro(); stable = fs.stablecoin_supply()

    # Base "level" panels: features = xs_z(level) + ts_z(level,63/252) + momentum@h x {xs_z, ts_z}
    levels = {
        "park": park,
        "funding": funding,
        "oi_level": oi,
        "taker": acc_panel("order_flow", "taker_buy_ratio"),
        "net_taker": acc_panel("order_flow", "net_taker_base"),
        "depth_imb": acc_panel("book_depth", "depth_imbalance"),
        "spread": acc_panel("spread_estimate", "cs_spread_bps"),
        "rv5m": acc_panel("realized_vol", "rv_5m"),
        "perp_basis": acc_panel("perp_basis"),
    }
    if exch_in is not None and exch_out is not None:
        levels["exch_net"] = (exch_in - exch_out)

    pool = {}
    # Returns momentum family (the big one): many horizons, xs + ts
    for h in [2, 3, 5, 7, 10, 14, 21, 28, 42, 63, 90, 120]:
        m = _to_grid(fs.log_returns_panel(horizon=h), grid)
        pool[f"ret_mom_{h}_xs"] = _xs_z(m)
        pool[f"ret_mom_{h}_ts"] = _ts_z(m, 252)

    # Every level family: level z's + momentum z's
    for nm, panel in levels.items():
        if panel is None:
            continue
        pool[f"{nm}_lvl_xs"] = _xs_z(panel)
        pool[f"{nm}_lvl_ts63"] = _ts_z(panel, 63)
        pool[f"{nm}_lvl_ts252"] = _ts_z(panel, 252)
        for h in [7, 14, 28, 63]:
            mom = panel.diff(h)
            pool[f"{nm}_mom{h}_xs"] = _xs_z(mom)
            pool[f"{nm}_mom{h}_ts"] = _ts_z(mom, 252)

    # Market-wide broadcast features (TS only) -> same value across assets each date
    def broadcast(series):
        s = pd.Series(series.values, index=pd.Index([str(d)[:10] for d in series.index], name="date"))
        s = s.reindex(grid)
        return pd.DataFrame({a: s for a in SYMBOLS})
    for col in ["btc_dominance_proxy", "eth_btc"]:
        if col in macro.columns:
            b = broadcast(macro[col])
            for h in [14, 28, 63]:
                pool[f"macro_{col}_mom{h}"] = _ts_z(b.diff(h), 252)
    if "total" in stable.columns:
        b = broadcast(stable["total"])
        for h in [14, 28]:
            pool[f"stable_growth{h}"] = _ts_z(b.pct_change(h), 252)

    return {k: v for k, v in pool.items() if v is not None}


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-03-31")
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    pool = build_pool(fs, grid)
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    print("="*86)
    print(f"FULL-POOL MODELS — {len(pool)} programmatic features across all data families | both linear+nonlinear")
    print("="*86)

    def build(dates, names):
        X = pd.DataFrame({f: pool[f].reindex(index=dates).stack() for f in names})
        X.index = X.index.set_names(["date","asset"]); X = X.replace([np.inf,-np.inf], np.nan)
        yy = y.reindex(index=dates).stack(); yy.index = yy.index.set_names(["date","asset"])
        ff = fwd_dm.reindex(index=dates).stack(); ff.index = ff.index.set_names(["date","asset"])
        J = X.join(yy.rename("y"), how="inner").join(ff.rename("f"), how="inner").dropna(subset=["y"])
        return J

    print(f"{'model':14} | " + " ".join(f"{y0[1][:4]:>16}" for y0 in FOLDS) + " |   MEAN")
    print(f"{'':14} | " + " ".join(f"{'OOSic / OOSauc':>16}" for _ in FOLDS) + " |")
    agg = {}
    for tag, mk in [
        ("linear-L2", lambda: LogisticRegression(C=1.0, penalty="l2", max_iter=3000, solver="lbfgs")),
        ("linear-L1", lambda: LogisticRegression(C=0.2, penalty="l1", max_iter=3000, solver="saga")),
        ("xgboost", "xgb"),
    ]:
        cells, ics, tr_ic = [], [], []
        for tr_end, te_s, te_e in FOLDS:
            tr_dates = grid[grid <= tr_end]; tr_dates = tr_dates[: len(tr_dates) - H - 14]
            te_dates = grid[(grid >= te_s) & (grid <= te_e)]
            # per-fold coverage gate: keep features with >=50% non-NaN on train
            cov = {f: pool[f].reindex(tr_dates).notna().mean().mean() for f in pool}
            names = [f for f, c in cov.items() if c >= 0.50]
            jtr, jte = build(tr_dates, names), build(te_dates, names)
            Xtr = jtr[names].fillna(0.0).to_numpy(); ytr = jtr["y"].astype(int).to_numpy()
            Xte = jte[names].fillna(0.0).to_numpy(); yte = jte["y"].astype(int).to_numpy()
            if mk == "xgb":
                from xgboost import XGBClassifier
                clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03, subsample=0.8,
                                    colsample_bytree=0.7, reg_lambda=2.0, min_child_weight=5,
                                    eval_metric="logloss", n_jobs=4, tree_method="hist").fit(Xtr, ytr)
                ptr = clf.predict_proba(Xtr)[:,1]; pte = clf.predict_proba(Xte)[:,1]
            else:
                sc = StandardScaler().fit(Xtr); clf = mk().fit(sc.transform(Xtr), ytr)
                ptr = clf.predict_proba(sc.transform(Xtr))[:,1]; pte = clf.predict_proba(sc.transform(Xte))[:,1]
            oos_ic = _rank_ic(pd.Series(pte, index=jte.index), jte["f"])
            oos_auc = roc_auc_score(yte, pte); train_ic = _rank_ic(pd.Series(ptr, index=jtr.index), jtr["f"])
            cells.append(f"{oos_ic:+.3f}/{oos_auc:.3f}"); ics.append(oos_ic); tr_ic.append(train_ic)
            agg.setdefault(tag, []).append((oos_ic, train_ic, len(names)))
        print(f"{tag:14} | " + " ".join(f"{c:>16}" for c in cells) + f" | {np.mean(ics):+.4f}")

    print("\n  per-fold feature counts (after coverage gate):",
          [agg['linear-L2'][i][2] for i in range(len(FOLDS))], "(book_depth/flow features drop pre-2023)")
    print("  train-vs-OOS IC (overfit check):")
    for tag in agg:
        tr = np.mean([a[1] for a in agg[tag]]); oo = np.mean([a[0] for a in agg[tag]])
        print(f"    {tag:12} train_IC {tr:+.3f}  OOS_IC {oo:+.3f}  gap {tr-oo:+.3f}")
    print("\n  Reference: 56-feature linear OOS IC was +0.034. Book cross-sectional IC ~0.02-0.05.")
    print("="*86)


if __name__ == "__main__":
    main()
