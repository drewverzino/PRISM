"""POOLED triple-barrier meta-labeling — ONE model, all assets, ML generates the signal.

The genuinely-untried configuration (vs the per-book AUC≈0.50 null and the pooled-direct-ML
net-of-cost null):

  PRIMARY (direction)   transparent pooled cross-sectional momentum sign  — NOT the books.
  LABELS                σ-scaled triple-barrier, optionally COST-AWARE (act=1 iff the primary's
                        bet nets POSITIVE after the asset's round-trip cost within the barrier
                        window). This trains directly on the only verdict that matters.
  META-MODEL            ONE pooled HistGradientBoostingClassifier on the full 292-feature pool
                        + regime posteriors (p_trending/p_choppy/p_stress) -> P(act) in [0,1].
  SIGNAL                side * P_act -> (date x asset), scored through scripts/auto/eval.Harness
                        (same harness as the books; comparison is WITHIN-harness — gotcha #1).

Causal by construction:
  - features: build_feature_library (ts_standardize applies shift(1)); regime posteriors are the
    same causal blended posteriors the books use.
  - labels: forward path over (t, t+h]; rows purged so labels are realized <= train_end - embargo.
  - walk-forward: expanding monthly refit; train on grid<=refit minus (H+EMBARGO) purge.

The LOAD-BEARING diagnostic is OOS AUC. If a pooled HGB on 292 feats + regime still cannot tell
when the primary's call pays after cost (AUC≈0.50), it is the same null in a stronger form.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.costs import DEFAULT_COST_BPS
from src.signals.ml.feature_pool import build_feature_library

# Reuse the standing Layer-3 harness for scoring (cached logrets/vol/books/regime; flat tiered cost).
from scripts.auto.eval import Harness, SCRATCH, GATE, OOS_START, OOS_END

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START = "2018-01-01"
POOL_PARQUET = SCRATCH / "auto_feature_pool.parquet"   # cached 292-feature pool (long), built once

# ----- config (sweepable) -----
CONFIG = dict(
    mode="direct",        # "direct": ML picks direction+size (symmetric multiclass). "meta": primary+gate.
    horizon=7,            # barrier window (days) — matches the harness fwd_dm H=7
    k=1.0,                # barrier width in units of sigma_p * sqrt(h/365)
    primary_lookback=28,  # XS-momentum lookback (the transparent control / meta-mode primary)
    cost_aware=True,      # cost dead-zone: |move| must beat round-trip cost to earn a +/-1 label
    regime_tag=True,      # add regime posteriors as features
    embargo=14,
)


def _to_grid(df: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def build_pool(grid: pd.Index, cols: list[str]) -> dict[str, pd.DataFrame]:
    """Build (or load) the causal 292-feature pool aligned to the harness grid/cols."""
    if POOL_PARQUET.exists():
        long = pd.read_parquet(POOL_PARQUET)
        return {c: long[c].unstack().reindex(index=grid, columns=cols) for c in long.columns}
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, OOS_END)
    pool = {n: _to_grid(df, grid).reindex(columns=cols) for n, df in build_feature_library(fs).items()}
    long = pd.concat({k: v.stack() for k, v in pool.items()}, axis=1)
    long.index = long.index.set_names(["date", "asset"])
    long.to_parquet(POOL_PARQUET)
    print(f"built + cached {len(pool)} features -> {POOL_PARQUET}", flush=True)
    return pool


def primary_side(logrets: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Transparent pooled cross-sectional momentum sign in {-1,0,+1}. Causal: trailing sum to t."""
    trail = logrets.rolling(lookback, min_periods=lookback // 2).sum()
    dm = trail.sub(trail.mean(axis=1), axis=0)
    return np.sign(dm).where(dm.notna(), 0.0)


def label_path(cum_signed: np.ndarray, barrier: float, cost: float, cost_aware: bool) -> int:
    """Triple-barrier label on a direction-signed cumulative-return path.

    Plain (cost_aware=False): 1 if +barrier reached before -barrier (PT first); 0 if SL first;
    on time-out, 1 if final signed return > 0.
    Cost-aware (cost_aware=True): the *exit* signed return must clear the round-trip `cost`
    hurdle to count as a profitable ACT (label 1); otherwise 0. PT exit ~= +barrier, SL exit ~=
    the realized cum at the stop, time-out exit = final cum.
    """
    hurdle = cost if cost_aware else 0.0
    for v in cum_signed:
        if v >= barrier:
            return 1 if (v - hurdle) > 0 else 0      # profit-take touched
        if v <= -barrier:
            return 0                                  # stop touched -> never clears cost
    return 1 if (cum_signed[-1] - hurdle) > 0 else 0  # time-out


def label_matrix(side: pd.DataFrame, logrets: pd.DataFrame, vol: pd.DataFrame,
                 train_dates: pd.Index, cfg: dict) -> dict[tuple, int]:
    """{(date, asset): 0/1} for train cells with a non-flat primary side and a full realized path."""
    dates = logrets.index
    pos_of = {d: i for i, d in enumerate(dates)}
    arr = logrets.to_numpy()
    h, k, ca = cfg["horizon"], cfg["k"], cfg["cost_aware"]
    scale = math.sqrt(h / 365.0)
    cols = list(logrets.columns)
    cost_of = {a: float(DEFAULT_COST_BPS.get(a, 0.005)) for a in cols}
    out: dict[tuple, int] = {}
    for d in train_dates:
        i = pos_of.get(d)
        if i is None or i + 1 + h > len(dates):
            continue                                  # no full forward window -> purge
        for j, a in enumerate(cols):
            s = side.at[d, a] if a in side.columns else 0.0
            v = vol.at[d, a] if a in vol.columns else np.nan
            if not np.isfinite(s) or s == 0 or not np.isfinite(v) or v <= 0:
                continue
            path = arr[i + 1: i + 1 + h, j]
            if np.isnan(path).any():
                continue
            cum_signed = (1.0 if s > 0 else -1.0) * np.cumsum(path)
            out[(d, a)] = label_path(cum_signed, k * v * scale, cost_of[a], ca)
    return out


def label_direction(cum: np.ndarray, barrier: float, cost: float, cost_aware: bool) -> int:
    """Symmetric triple-barrier on the UNSIGNED forward path -> {-1, 0, +1}.

    +1 if the up-barrier is touched first, -1 if the down-barrier first, else the sign of the final
    cumulative return. Cost-aware: a touch/timeout only earns +/-1 if the move clears the round-trip
    `cost` hurdle; inside the cost dead-zone the label is 0 (flat — not worth trading after costs).
    """
    hurdle = cost if cost_aware else 0.0
    for v in cum:
        if v >= barrier:
            return 1 if v > hurdle else 0
        if v <= -barrier:
            return -1 if (-v) > hurdle else 0
    f = float(cum[-1])
    if f > hurdle:
        return 1
    if f < -hurdle:
        return -1
    return 0


def label_matrix_direct(logrets: pd.DataFrame, vol: pd.DataFrame, train_dates: pd.Index,
                        cfg: dict) -> dict[tuple, int]:
    """{(date, asset): -1/0/+1} symmetric cost-aware triple-barrier — NO primary; the label IS direction."""
    dates = logrets.index
    pos_of = {d: i for i, d in enumerate(dates)}
    arr = logrets.to_numpy()
    h, k, ca = cfg["horizon"], cfg["k"], cfg["cost_aware"]
    scale = math.sqrt(h / 365.0)
    cols = list(logrets.columns)
    cost_of = {a: float(DEFAULT_COST_BPS.get(a, 0.005)) for a in cols}
    out: dict[tuple, int] = {}
    for d in train_dates:
        i = pos_of.get(d)
        if i is None or i + 1 + h > len(dates):
            continue                                  # no full forward window -> purge
        for j, a in enumerate(cols):
            v = vol.at[d, a] if a in vol.columns else np.nan
            if not np.isfinite(v) or v <= 0:
                continue
            path = arr[i + 1: i + 1 + h, j]
            if np.isnan(path).any():
                continue
            out[(d, a)] = label_direction(np.cumsum(path), k * v * scale, cost_of[a], ca)
    return out


def stack(pool: dict[str, pd.DataFrame], names: list[str], dates: pd.Index) -> pd.DataFrame:
    X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
    X.index = X.index.set_names(["date", "asset"])
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def run(cfg: dict) -> dict:
    H = Harness()
    grid, cols = H.grid, H.cols
    logrets = pd.read_parquet(SCRATCH / "auto_logrets.parquet")
    logrets.index = pd.Index([str(d)[:10] for d in logrets.index], name="date")
    logrets = logrets.reindex(index=grid, columns=cols)
    vol = H.vol.reindex(index=grid, columns=cols)
    post = H.post[["p_trending", "p_choppy", "p_stress"]].reindex(grid).ffill().fillna(1 / 3)

    pool = build_pool(grid, cols)
    feat_names = list(pool.keys())
    side = primary_side(logrets, cfg["primary_lookback"])     # transparent XS-mom control

    # monthly expanding walk-forward refits over OOS
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    h, emb = cfg["horizon"], cfg["embargo"]

    ml = pd.DataFrame(np.nan, index=grid, columns=cols)       # ML signal cells: P(long) - P(short)
    class_tot: dict[int, int] = {}

    def add_regime(X: pd.DataFrame) -> pd.DataFrame:
        if not cfg["regime_tag"]:
            return X
        reg = post.reindex([d for d, _ in X.index])
        reg.index = X.index
        return pd.concat([X, reg], axis=1)

    for i, r in enumerate(refits):
        tr = grid[grid <= r]
        tr = tr[: len(tr) - h - emb]                  # purge: labels realized <= r - embargo
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        if len(tr) < 252 or len(seg) == 0:
            continue
        labels = label_matrix_direct(logrets, vol, tr, cfg)
        if len(labels) < 500:
            continue
        y = pd.Series(labels)
        if y.nunique() < 2:
            continue
        Xtr = add_regime(stack(pool, feat_names, tr))
        y = y.reindex(Xtr.index).dropna()
        Xtr = Xtr.reindex(y.index)
        if y.nunique() < 2 or len(y) < 500:
            continue
        for c, n in y.value_counts().items():
            class_tot[int(c)] = class_tot.get(int(c), 0) + int(n)
        model = HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0,
            min_samples_leaf=200, early_stopping=True, validation_fraction=0.15,
            random_state=0, class_weight="balanced",
        )
        model.fit(Xtr.to_numpy(), y.astype(int).to_numpy())
        # in-segment OOS prediction -> direction+size = P(long) - P(short)
        Xseg = add_regime(stack(pool, feat_names, seg))
        proba = model.predict_proba(Xseg.to_numpy())
        classes = list(model.classes_)
        pu = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(Xseg))
        pdn = proba[:, classes.index(-1)] if -1 in classes else np.zeros(len(Xseg))
        sc = pd.Series(pu - pdn, index=Xseg.index)
        ml.loc[seg] = sc.unstack().reindex(index=seg, columns=cols).values
        if i % 12 == 0:
            print(f"  fold {i + 1}/{len(refits)} ({r})  labelled={len(y)}  "
                  f"classes={dict(sorted(y.value_counts().items()))}", flush=True)

    sig = ml.reindex(index=grid, columns=cols)                # direction + size, in [-1, +1]
    sig_primary = side.reindex(index=grid, columns=cols).astype(float)

    # headline OOS rank-IC of the ML signal vs fwd_dm (same basis as the prior 0.054 figure)
    icser = H._daily_ic(sig)[0]
    oos_ic = float(icser[(icser.index >= OOS_START) & (icser.index <= OOS_END)].mean())
    ic_year = {str(yy): round(float(icser[[str(d)[:4] == str(yy) for d in icser.index]].mean()), 4)
               for yy in [2020, 2021, 2022, 2023, 2024, 2025, 2026]}
    tot = sum(class_tot.values()) or 1
    class_rate = {str(k): round(v / tot, 3) for k, v in sorted(class_tot.items())}
    return dict(H=H, sig=sig, sig_primary=sig_primary, oos_ic=round(oos_ic, 4),
                ic_year=ic_year, class_rate=class_rate)


def _score(H: Harness, sig: pd.DataFrame, sizing: str, neutralize: bool) -> dict:
    from src.validation.bootstrap_ci import sharpe_bootstrap_ci
    s, tn = H.backtest(sig, sizing, "none", neutralize)
    g = lambda yrs: H_sharpe(s[s.index.year.isin(yrs)])
    ci = sharpe_bootstrap_ci(s.dropna(), n_reps=5000, block_length=6, seed=42)
    return dict(gate=round(g(GATE), 3), whole21=round(H_sharpe(s[s.index.year >= 2021]), 3),
                whole20=round(H_sharpe(s), 3), turn=round(tn, 3),
                ci_lo=round(ci["ci_lower"], 3), ci_hi=round(ci["ci_upper"], 3),
                per_year={str(y): round(g([y]), 2) for y in [2020, 2021, 2022, 2023, 2024, 2025, 2026]})


def H_sharpe(s: pd.Series) -> float:
    return float(s.mean() / s.std() * math.sqrt(52)) if len(s) > 2 and s.std() else 0.0


def main() -> None:
    import os
    # horizon overridable via env (TBM_HORIZON=1 -> daily next-day prediction); smaller embargo at h<=2.
    h = int(os.environ.get("TBM_HORIZON", CONFIG["horizon"]))
    cfg = {**CONFIG, "horizon": h, "embargo": 5 if h <= 2 else CONFIG["embargo"]}
    tag = "direct" if h == 7 else f"h{h}"
    print("=" * 96)
    print("POOLED DIRECT TRIPLE-BARRIER (ML picks direction + size) —", cfg)
    print("=" * 96)
    R = run(cfg)
    H = R["H"]
    # persist signals so the sizer/diagnostics can iterate cheaply (no 15-min walk-forward re-run)
    sig_path = SCRATCH / f"tbm_{tag}_sig.parquet"
    R["sig"].to_parquet(sig_path)
    R["sig_primary"].to_parquet(SCRATCH / "tbm_xsmom_sig.parquet")
    print(f"saved ML sig -> {sig_path}")

    print(f"\nlabel class rates {{-1: short, 0: flat, +1: long}}: {R['class_rate']}")
    print(f"OOS rank-IC of ML signal (P_long - P_short) vs fwd_dm: {R['oos_ic']:.4f}")
    print("  prior reference: plain sign-target full-pool IC 0.054-0.069; triple-barrier-as-target ~half.")
    print(f"  per-year IC: {R['ic_year']}")

    print("\n--- net-of-cost scoring (within-harness; flat tiered cost; boot95 = stationary block CI) ---")
    print(f"{'variant':30} {'gate':>6} {'whole21':>7} {'whole20':>7} {'turn':>6} {'boot95 CI':>16}")
    rng = np.random.default_rng(0)
    rows = [
        ("books (cvx_regime)", H.books, "cvx_regime", True),
        ("noise placebo (cvx_regime)", None, "cvx_regime", True),
        ("XS-mom primary (carver,dirp)", R["sig_primary"], "carver", False),
        ("ML-direct (carver,dir-pres)", R["sig"], "carver", False),
        ("ML-direct (carver,neutral)", R["sig"], "carver", True),
        ("ML-direct (cvx_regime)", R["sig"], "cvx_regime", True),
    ]
    for name, sig, sizing, neut in rows:
        if sig is None:
            bk = H.books.reindex(index=H.grid, columns=H.cols)
            sig = pd.DataFrame(rng.standard_normal((len(H.grid), len(H.cols))),
                               index=H.grid, columns=H.cols).where(bk.notna())
        m = _score(H, sig, sizing, neut)
        print(f"{name:30} {m['gate']:>6} {m['whole21']:>7} {m['whole20']:>7} {m['turn']:>6} "
              f"[{m['ci_lo']:>6},{m['ci_hi']:>6}]")
        if name.startswith("ML-direct (carver,dir-pres)") or name.startswith("books"):
            print(f"{'  per-year':30} {m['per_year']}")
    print("=" * 96)
    print("READ: ML-direct must beat the NOISE PLACEBO decisively AND approach BOOKS net-of-cost to matter.")
    print("If headline IC ~<= the prior ~0.03 triple-barrier-target and gate << books -> same null, stronger.")
    print("=" * 96)


if __name__ == "__main__":
    main()
