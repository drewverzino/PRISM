"""LAYER 1.5 — regime-conditional per-family IC (the routing-table measurement).

The whole thesis (per prism-meta-labeling-null.md): the books beat raw ML BECAUSE of regime-IC
routing. An UNCONDITIONAL per-family IC mismeasures a family whose edge is regime-specific
(e.g. momentum +IC in trending, ~0/-IC in choppy averages to mush). This script measures each
family's OOS rank-IC WITHIN each causal dominant regime (from the cached .blended_posterior),
which is (a) the correct diagnostic and (b) the 5x3 routing table for the Layer-2 combine.

Pure MEASUREMENT — no overfit risk and no leak: bucketing realized OOS dates by regime and
correlating the (already-causal, walk-forward) family score vs the realized forward return is the
same kind of backward-looking diagnostic as the per-year IC, just bucketed by regime instead of
calendar year. (The leak concern only arises when PAST IC sets FUTURE weights — that is Layer 2,
done separately with explicit purging.)

Also persists the per-family WF scores to parquet so Layer 2 reuses them without recompute.
"""
from __future__ import annotations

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
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
COV_MIN, K_LIN = 0.50, 5
REGIMES = ["trending", "choppy", "stress"]
SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
POST_PARQUET = SCRATCH / "blended_posterior.parquet"
SCORES_PARQUET = SCRATCH / "family_scores_lin_top5.parquet"


def _to_grid(df, grid):
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _rank_ic(score: pd.Series, fwd: pd.Series) -> float:
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _n_dates(score: pd.Series, fwd: pd.Series) -> int:
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    return sum(1 for _, g in df.groupby(level="date")
              if g["s"].nunique() > 2 and g["f"].nunique() > 2)


def _rowcorr(rF, rY):
    a = rF.sub(rF.mean(axis=1), axis=0)
    b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def _xs_z(P):
    return P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


def build_family_scores(fs, grid, cols, fwd_dm, y, pool, families) -> dict[str, pd.DataFrame]:
    """Per-family linear top-5 WF scores (identical harness to ensemble_layer1.py)."""
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in
              pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    Pc = {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMILIES}

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date", "asset"])
        J = stack(names, tr).join(ytr.rename("yv"), how="inner").dropna(subset=["yv"])
        yv = J["yv"].astype(int).to_numpy(); Xall = J[names]; Xseg = stack(names, seg)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            ic_mean[f] = ics.mean() if len(ics) else 0.0
        for fam in FAMILIES:
            fam_names = [f for f in families[fam] if f in set(names)]
            sel = sorted(fam_names, key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if not sel:
                continue
            sc = StandardScaler().fit(Xall[sel].to_numpy())
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(
                sc.transform(Xall[sel].to_numpy()), yv)
            pse = clf.predict_proba(sc.transform(Xseg[sel].to_numpy()))[:, 1]
            Pc[fam].loc[seg] = (pd.Series(pse, index=Xseg.index).unstack()
                                .reindex(index=seg, columns=cols).values)
    return Pc


def main() -> None:
    if not POST_PARQUET.exists():
        raise SystemExit(f"missing {POST_PARQUET} — run scripts/_dump_regime_posteriors.py first")

    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    cols = list(rets.columns)
    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)

    Pc = build_family_scores(fs, grid, cols, fwd_dm, y, pool, families)
    # persist for Layer 2 (long (date,asset) x family; union of per-family non-NaN cells)
    long = pd.concat({fam: Pc[fam].stack() for fam in FAMILIES}, axis=1)
    long.index = long.index.set_names(["date", "asset"])
    long.to_parquet(SCORES_PARQUET)

    # naive equal-weight combine (XS-z each family, nanmean across families)
    layers = np.stack([_xs_z(Pc[fam]).reindex(index=grid, columns=cols).values for fam in FAMILIES])
    with np.errstate(invalid="ignore"):
        combined = pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    # causal dominant regime per date
    bp = pd.read_parquet(POST_PARQUET)
    bp.index = pd.Index([str(d)[:10] for d in bp.index], name="date")
    dom = bp[["p_trending", "p_choppy", "p_stress"]].idxmax(axis=1).str.replace("p_", "")
    dom = dom.reindex(grid)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    gdates = oos[pd.Series(oos).str[:4].isin([str(yy) for yy in GATE]).values]

    def ic_on(P, dates):
        s = P.reindex(dates).stack();
        if s.empty: return float("nan"), 0
        s.index = s.index.set_names(["date", "asset"])
        f = fwd_dm.reindex(dates).stack().reindex(s.index)
        return _rank_ic(s, f), _n_dates(s, f)

    def regime_dates(scope, reg):
        d = scope[(dom.reindex(scope) == reg).values]
        return d

    print("=" * 110)
    print("LAYER 1.5 — regime-conditional per-family OOS rank-IC (causal dominant regime)")
    print("=" * 110)
    print("dominant-regime day counts:")
    print("  whole OOS:", {r: int((dom.reindex(oos) == r).sum()) for r in REGIMES})
    print("  gate 22-24:", {r: int((dom.reindex(gdates) == r).sum()) for r in REGIMES})

    for scope_name, scope in [("WHOLE OOS (incl. spent 2025 / partial 2026)", oos),
                              ("GATE 2022-2024 ONLY", gdates)]:
        print(f"\n--- {scope_name} ---")
        print(f"{'family':16} {'overall':>9} | "
              + " ".join(f"{r:>16}" for r in REGIMES))
        print(f"{'':16} {'IC':>9} | " + " ".join(f"{'IC':>9}{'(nday)':>7}" for _ in REGIMES))
        for fam in [*FAMILIES, "COMBINED"]:
            P = combined if fam == "COMBINED" else Pc[fam]
            o_ic, _ = ic_on(P, scope)
            cells = []
            for r in REGIMES:
                ic, nd = ic_on(P, regime_dates(scope, r))
                cells.append(f"{ic:>9.3f}{nd:>7d}")
            print(f"{fam:16} {o_ic:>9.3f} | " + " ".join(cells))

    print("\n" + "=" * 110)
    print("READ: is each family's IC REGIME-DEPENDENT? (e.g. momentum strong in trending, weak/neg")
    print("in choppy?) If families specialize by regime, a regime-conditional combine should beat the")
    print("naive equal-weight — that is the books' routing mechanism. Thin-regime cells (low nday) are")
    print("noisy (Rule 9) — weight the high-count cells. Stress is usually rare; read it cautiously.")
    print("=" * 110)


if __name__ == "__main__":
    main()
