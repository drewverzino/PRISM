"""Refresh the 2026 WFCV fold with data through 2026-07-09.

Re-runs ALL five 18-asset folds via the exact dump_results.py machinery
(run_walk_forward_cv + serialize_fold + _agg_simple + the W-FRI simple
benchmark construction). Folds 2022-2025 have fully pinned train/test windows
on unchanged historical data, so they double as an integrity check: if they do
not reproduce the canonical wfcv_18asset.json values, the backfill disturbed
history and the refresh must be aborted. Output goes to a .new file — the
canonical JSON is only replaced after review.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/amv10802/Desktop/PRISM")
spec = importlib.util.spec_from_file_location(
    "dr", ROOT / "scripts/presentation/dump_results.py")
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)

def main() -> None:
    END_NEW = "2026-07-09"
    folds = list(dr.WFCV_FOLDS_18[:4]) + [("2020-01-01", "2025-12-31", "2026-01-01", END_NEW)]

    print(f"Running 5 folds, 2026 fold extended to {END_NEW} ...")
    wf18 = dr.run_walk_forward_cv(str(dr.DB_PATH), dr.DEFAULT_SYMBOLS, folds=folds,
                                  base_kwargs=dr.COMBINED_E2_BV26, parallel=True)

    # --- benchmarks to END_NEW, replicating dump_results' W-FRI simple construction ---
    store = dr.DataStore(dr.DB_PATH)
    fs = dr.FeatureStore(store=store, symbols=dr.DEFAULT_SYMBOLS, start=dr.START, end=END_NEW)
    btc_close = fs.close("BTC").dropna()
    btc_close.index = pd.to_datetime(btc_close.index)
    btc_weekly_simple = dr.to_simple(
        np.log(btc_close).diff().resample("W-FRI").sum().dropna()).rename("btc")
    import yfinance as yf
    spy_px = yf.download("SPY", start=dr.START, end=END_NEW, progress=False,
                         auto_adjust=True)["Close"].squeeze()
    spy_px.index = pd.to_datetime(spy_px.index).normalize()
    spy_weekly_simple = dr.to_simple(
        np.log(spy_px / spy_px.shift(1)).dropna().resample("W-FRI").sum().dropna()).rename("spy")
    store.close()

    payload = {
        "symbols": dr.DEFAULT_SYMBOLS,
        "folds": [dr.serialize_fold(f, btc_weekly_simple, spy_weekly_simple)
                  for f in wf18.fold_results],
        "aggregate": dr._agg_simple(wf18),
        "benchmark_comparison": wf18.benchmark_comparison,
    }

    old = json.loads((ROOT / "docs/presentation/data/wfcv_18asset.json").read_text())

    print("\n=== INTEGRITY CHECK: folds 2022-2025 must reproduce ===")
    all_ok = True
    for i in range(4):
        o, n = old["folds"][i], payload["folds"][i]
        for k in ("oos_sharpe", "oos_cagr", "oos_max_dd", "n_weekly_obs", "btc_bh_sharpe"):
            a, b = o[k], n[k]
            ok = (abs(a - b) < 1e-6) if isinstance(a, float) else (a == b)
            all_ok &= ok
            flag = "OK      " if ok else "MISMATCH"
            print(f"{flag} fold {2022+i} {k}: old={a}  new={b}")

    of, nf = old["folds"][4], payload["folds"][4]
    print("\n=== 2026 FOLD ===")
    for k in ("test", "oos_sharpe", "n_weekly_obs", "oos_cagr", "oos_max_dd", "btc_bh_sharpe"):
        print(f"  {k}: old={of[k]}  ->  new={nf[k]}")
    print("\naggregate old:", {k: round(v, 4) if isinstance(v, float) else v
                               for k, v in old["aggregate"].items()})
    print("aggregate new:", {k: round(v, 4) if isinstance(v, float) else v
                             for k, v in payload["aggregate"].items()})

    out = ROOT / "docs/presentation/data/wfcv_18asset.json.new"
    out.write_text(json.dumps(payload, default=str))
    print(f"\n{'INTEGRITY OK' if all_ok else '*** INTEGRITY FAILURE — DO NOT SHIP ***'}"
          f" — written to {out} (canonical file untouched)")


if __name__ == "__main__":
    main()
