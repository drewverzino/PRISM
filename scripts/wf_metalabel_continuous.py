"""Continuous walk-forward of the triple-barrier meta-label (LINEAR) over the ENTIRE period,
for ALL THREE books.

Expanding window, refit MONTHLY, causal (purge = horizon + embargo). Per book: one uninterrupted
OOS P_act track across 2022-01 -> 2026-06. Then:
  1. continuous OOS AUC of each book's meta-label (whole period + per-year),
  2. net-of-cost: ungated baseline vs each-book-gated vs ALL-books-gated, over the OOS span.

The ungated baseline (all raw book signals) is identical for every book -> run once. Gate = 2022-2024;
2025 = spent holdout, 2026 = partial/live (flagged, not a gate).
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.ct import CTBook
from src.signals.books.tf import TFBook
from src.signals.books.fc import FCBook
from src.signals.ml.meta_label import MetaLabelPipeline, triple_barrier_label_matrix

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, K, EMBARGO = 7, 1.0, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
BOOKS = ["tf", "ct", "fc"]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
GATE_YEARS = [2022, 2023, 2024]
ALL_YEARS = [2022, 2023, 2024, 2025, 2026]   # ENTIRE fold period (2025 spent, 2026 partial)


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _sharpe(d):
    w = d.resample("W-FRI").sum()
    return float(w.mean()/w.std()*math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = _to_grid(fs.parkinson_vol_panel(window=21), grid)

    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in BOOKS}
    panels_by = {b: {k: _to_grid(v, grid) for k, v in _BOOKS[b]().compute_panels(fs).items()} for b in BOOKS}

    oos_dates = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    months = pd.Series(oos_dates).groupby(pd.to_datetime(oos_dates).to_period("M")).min().tolist()
    refit_dates = [str(d)[:10] for d in months]

    print("="*82)
    print(f"CONTINUOUS WALK-FORWARD META-LABEL (linear) — ALL BOOKS | {len(refit_dates)} monthly refits")
    print(f"OOS {OOS_START}..{OOS_END} | H={H} | gate years {GATE_YEARS}")
    print("="*82)

    # ---- Walk-forward P_act per book + continuous OOS AUC ----
    P_wf = {}
    print("\n[1] Continuous OOS AUC of each book's meta-label (whole period + per gate year)")
    print(f"    {'book':5} {'whole':>7} | " + " ".join(f"{y:>7}" for y in GATE_YEARS) +
          f" | {'2025*':>7} {'2026^':>7}   (*spent ^partial)")
    for b in BOOKS:
        s_b, panels = raw[b], panels_by[b]
        P = pd.DataFrame(np.nan, index=grid, columns=s_b.columns)
        for i, r in enumerate(refit_dates):
            seg_end = refit_dates[i + 1] if i + 1 < len(refit_dates) else None
            try:
                pipe = MetaLabelPipeline(horizon=H, k=K, embargo=EMBARGO).fit(s_b, rets, vol, panels, r)
                pr = pipe.predict(panels)
            except Exception:
                continue
            seg = (grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))
            P.loc[grid[seg]] = pr.loc[grid[seg]].values
        P_wf[b] = P

        labels = triple_barrier_label_matrix(s_b, rets, vol, H, K, oos_dates)
        recs = [(d, int(y), float(P.at[d, a])) for (d, a), y in labels.items()
                if d in P.index and a in P.columns and pd.notna(P.at[d, a])]
        da = pd.DataFrame(recs, columns=["date", "y", "p"]); da["date"] = pd.to_datetime(da["date"])
        whole = roc_auc_score(da["y"], da["p"]) if da["y"].nunique() > 1 else float("nan")
        per = {}
        for yr in GATE_YEARS + [2025, 2026]:
            g = da[da["date"].dt.year == yr]
            per[yr] = roc_auc_score(g["y"], g["p"]) if len(g) and g["y"].nunique() > 1 else float("nan")
        print(f"    {b.upper():5} {whole:>7.3f} | " + " ".join(f"{per[y]:>7.3f}" for y in GATE_YEARS) +
              f" | {per[2025]:>7.3f} {per[2026]:>7.3f}")

    # ---- Net-of-cost: ungated baseline vs each-book-gated vs all-gated ----
    gated = {b: raw[b].copy() for b in BOOKS}
    for b in BOOKS:
        gated[b].loc[oos_dates] = (raw[b] * P_wf[b]).clip(-1.0, 1.0).loc[oos_dates].values

    overrides = {"ungated": {b: raw[b] for b in BOOKS}}
    for b in BOOKS:
        overrides[f"{b}_gated"] = {n: (gated[b] if n == b else raw[n]) for n in BOOKS}
    overrides["all_gated"] = {b: gated[b] for b in BOOKS}

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    print(f"\n[2] Net-of-cost OOS Sharpe ({len(overrides)} pipeline runs over full span)...", flush=True)
    res = {}
    for name, ovr in overrides.items():
        res[name] = run_v4_pipeline(fs, SYMBOLS, book_scores_override=ovr, **common)
        print(f"    ...{name} done", flush=True)

    def oos(name, lo=OOS_START, hi=OOS_END):
        d = res[name].daily_returns.copy(); d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(lo)) & (d.index <= pd.Timestamp(hi))]

    du = oos("ungated"); u_whole = _sharpe(du); u_gate = _sharpe(du[du.index.year.isin(GATE_YEARS)])
    yr_hdr = " ".join(f"{y:>7}" for y in ALL_YEARS)
    # Ungated baseline absolute Sharpe across the ENTIRE fold period.
    print(f"\n    UNGATED baseline net Sharpe:  whole {u_whole:+.3f}  gate(22-24) {u_gate:+.3f}")
    print(f"    {'(per year)':12} {yr_hdr}   (2025 spent, 2026 partial)")
    print(f"    {'ungated':12} " + " ".join(f"{_sharpe(du[du.index.year==y]):>+7.3f}" for y in ALL_YEARS))
    # Each variant's Δ vs ungated across the ENTIRE fold period.
    print(f"\n    {'variant Δ':12} {'whole':>7} {'gate':>7} | {yr_hdr}   (Δ vs ungated)")
    for name in [f"{b}_gated" for b in BOOKS] + ["all_gated"]:
        dg = oos(name)
        whole_d = _sharpe(dg) - u_whole
        gate_d = _sharpe(dg[dg.index.year.isin(GATE_YEARS)]) - _sharpe(du[du.index.year.isin(GATE_YEARS)])
        per = [_sharpe(dg[dg.index.year == y]) - _sharpe(du[du.index.year == y]) for y in ALL_YEARS]
        print(f"    {name:12} {whole_d:>+7.3f} {gate_d:>+7.3f} | " + " ".join(f"{p:>+7.3f}" for p in per))

    print("\n" + "="*82)
    print("Read: AUC ~0.5 across books + gate-year Sharpe Δ sign-inconsistent / ~0 => meta-label is a")
    print("null under continuous walk-forward for ALL books -> ship the ungated books.")
    print("="*82)


if __name__ == "__main__":
    main()
