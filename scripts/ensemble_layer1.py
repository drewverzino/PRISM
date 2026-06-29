"""LAYER 1 of the learned multi-book: 5 per-family parsimony "mini-books" + naive combine.

Architecture (this script builds ONLY Layer 1):
  - Partition the 292-feature pool into 5 economic families (scripts/ensemble_families.py).
  - Per family, per causal monthly walk-forward fold (expanding train, purge H + embargo):
      within-family top-K selection by mean-per-date-IC  ->  L2 logistic  ->  per-family score.
  - Naive equal-weight combination: cross-sectionally z-score each family score per date, then
    average across families (NaN-families drop out per cell).
  - Baseline: the single-model whole-pool top-10 parsimony model (reproduced in THIS harness,
    so the comparison is apples-to-apples — the cited ~0.091 whole / ~0.073 gate).

Discipline (matches feature_selection_icir.py / wf_fullpool_netcost.py exactly):
  - Target: cross-sectionally demeaned forward-7d-return SIGN (`fwd_dm > 0`). XS-relative, so
    `market_wide` broadcast features carry ~0 per-date rank-IC by construction.
  - ONE selection method everywhere: mean-per-date-IC (`_rowcorr` mean over train), |IC| ranked.
  - Causal: per-fold expanding train, purge last H + EMBARGO rows; features causal; coverage
    gate evaluated on TRAIN only.
  - Verdict reported: OOS rank-IC (whole + per year). Gate = 2022/2023/2024 ONLY. 2025 = SPENT
    holdout (reported, never gated). 2026 = partial/live (reported).

  *** GROSS rank-IC is NOT a net-of-cost edge. *** This script measures only whether the
  per-family decomposition + naive combine matches/beats the single parsimony model on OOS
  rank-IC. Net-of-cost vs the books (Layer 3) is a separate gate and the only one that ships.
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
ALL_Y = [2022, 2023, 2024, 2025, 2026]
KS_FAMILY = [3, 5]      # within-family parsimony
K_BASELINE = 10         # whole-pool single-model parsimony baseline
COV_MIN = 0.50          # train coverage gate (matches the reference scripts)


def _to_grid(df: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _rank_ic(score: pd.Series, fwd: pd.Series) -> float:
    """Mean per-date Spearman IC of a stacked (date,asset) score vs forward return."""
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _rowcorr(rF: pd.DataFrame, rY: pd.DataFrame) -> pd.Series:
    """Per-date cross-sectional Pearson corr of ranked panels = per-date Spearman IC series."""
    a = rF.sub(rF.mean(axis=1), axis=0)
    b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def _xs_z(P: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date (puts heterogeneous family scores on one scale)."""
    return P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    cols = list(rets.columns)

    # XS-demeaned forward-7d-return sign target (identical to the reference scripts)
    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)  # {family: [name,...]}

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in
              pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    # configs: each family at each K, the whole-pool baseline. (combined computed post-hoc.)
    fam_cfgs = [f"{fam}_K{k}" for fam in FAMILIES for k in KS_FAMILY]
    configs = fam_cfgs + [f"baseline_top{K_BASELINE}"]
    Pc = {c: pd.DataFrame(np.nan, index=grid, columns=cols) for c in configs}
    tr_ic = {c: [] for c in configs}
    nfe = {c: [] for c in configs}

    def stack(names: list[str], dates: pd.Index) -> pd.DataFrame:
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def fit_pred(sel: list[str], Xall: pd.DataFrame, Xseg: pd.DataFrame,
                 yv: np.ndarray, tr: pd.Index, seg: pd.Index, key: str) -> None:
        if not sel:
            nfe[key].append(0)
            tr_ic[key].append(float("nan"))
            return
        Xt, Xs = Xall[sel].to_numpy(), Xseg[sel].to_numpy()
        sc = StandardScaler().fit(Xt)
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xt), yv)
        ptr = clf.predict_proba(sc.transform(Xt))[:, 1]
        pse = clf.predict_proba(sc.transform(Xs))[:, 1]
        tr_ic[key].append(_rank_ic(pd.Series(ptr, index=Xall.index),
                                   fwd_dm.reindex(tr).stack().reindex(Xall.index)))
        Pc[key].loc[seg] = (pd.Series(pse, index=Xseg.index).unstack()
                            .reindex(index=seg, columns=cols).values)
        nfe[key].append(len(sel))

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]
        tr = tr[: len(tr) - H - EMBARGO]                      # purge + embargo
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]

        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        ytr = y.reindex(tr).stack()
        ytr.index = ytr.index.set_names(["date", "asset"])
        J = stack(names, tr).join(ytr.rename("yv"), how="inner").dropna(subset=["yv"])
        yv = J["yv"].astype(int).to_numpy()
        Xall = J[names]
        Xseg = stack(names, seg)

        # ONE selection signal: per-feature mean-per-date-IC over the train window.
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            ic_mean[f] = ics.mean() if len(ics) else 0.0

        by_ic_all = sorted(names, key=lambda f: -abs(ic_mean[f]))
        fit_pred(by_ic_all[:K_BASELINE], Xall, Xseg, yv, tr, seg, f"baseline_top{K_BASELINE}")

        for fam in FAMILIES:
            fam_names = [f for f in families[fam] if f in set(names)]
            by_ic_fam = sorted(fam_names, key=lambda f: -abs(ic_mean[f]))
            for k in KS_FAMILY:
                fit_pred(by_ic_fam[:k], Xall, Xseg, yv, tr, seg, f"{fam}_K{k}")

    # ---- naive equal-weight combination (XS-z each family, nanmean across families) ----
    combined = {}
    for k in KS_FAMILY:
        layers = np.stack([_xs_z(Pc[f"{fam}_K{k}"]).reindex(index=grid, columns=cols).values
                           for fam in FAMILIES])
        with np.errstate(invalid="ignore"):
            combined[f"COMBINED_K{k}"] = pd.DataFrame(np.nanmean(layers, axis=0),
                                                      index=grid, columns=cols)

    # ---- report ----
    def ic_for(P: pd.DataFrame, dates: pd.Index) -> float:
        s = P.reindex(dates).stack()
        if s.empty:
            return float("nan")
        s.index = s.index.set_names(["date", "asset"])
        return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))

    def gate_dates() -> pd.Index:
        return oos[pd.Series(oos).str[:4].isin([str(y) for y in GATE]).values]

    print("=" * 104)
    print("LAYER 1 — 5 per-family parsimony mini-books + naive combine vs single-model baseline")
    print(f"(XS-demeaned fwd-{H}d-sign target, causal monthly WF, {len(refits)} refits, "
          f"purge {H}+embargo {EMBARGO}, sel=mean-per-date-IC)")
    print("=" * 104)
    sizes = {f: len(families[f]) for f in FAMILIES}
    print("family sizes:", sizes)
    hdr = (f"{'config':22} {'nfeat':>5} {'wholeIC':>8} {'gateIC':>7} | "
           f"{'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6} | {'trainIC':>7} {'gap':>6}")
    gdates = gate_dates()

    def row(name: str, P: pd.DataFrame, nfeat, tic) -> None:
        whole = ic_for(P, oos)
        gate = ic_for(P, gdates)
        per = {yr: ic_for(P, grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
        gap = (tic - whole) if (tic == tic) else float("nan")
        print(f"{name:22} {nfeat:>5} {whole:>8.4f} {gate:>7.4f} | "
              + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y)
              + f" | {tic:>7.3f} {gap:>6.3f}")

    print("\n-- per-family mini-books --")
    print(hdr)
    for fam in FAMILIES:
        for k in KS_FAMILY:
            c = f"{fam}_K{k}"
            row(c, Pc[c], int(round(np.mean(nfe[c]))), float(np.nanmean(tr_ic[c])))
        print()

    print("-- naive equal-weight combination & single-model baseline --")
    print(hdr)
    for k in KS_FAMILY:
        row(f"COMBINED_K{k}", combined[f"COMBINED_K{k}"], len(FAMILIES) * k, float("nan"))
    bc = f"baseline_top{K_BASELINE}"
    row(bc, Pc[bc], int(round(np.mean(nfe[bc]))), float(np.nanmean(tr_ic[bc])))

    print("=" * 104)
    print("READ: does any family carry standalone OOS rank-IC? does the naive combine match/beat")
    print(f"the single-model baseline (~0.091 whole / ~0.073 gate)? 2025/2026 reported, NOT gated.")
    print("Caveat: onchain_macro is ~all market_wide broadcasts -> ~0 XS-IC BY CONSTRUCTION of the")
    print("XS-relative target; it matters for market exposure/regime, not cross-sectional selection.")
    print("GROSS IC != net-of-cost edge. Net-of-cost vs books (Layer 3) is the only shippable gate.")
    print("=" * 104)


if __name__ == "__main__":
    main()
