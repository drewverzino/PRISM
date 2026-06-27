"""Before/after cost re-validation battery (CLAUDE.md §6 deferred gate).

Runs up to 3 cells through the full validation battery, SEQUENTIALLY (one heavy
backtest at a time — see the lake memory-thrash note in CLAUDE.md / memory):

    A: old data, flat cost      -> data/prism.db.pre_lake_baseline, cost_model=flat
    B: new data, flat cost      -> data/prism.db,                   cost_model=flat
    C: new data, empirical @10MM-> data/prism.db, empirical, cost_nav=$10MM, cap=0.10

Cell "old data x empirical" is INFEASIBLE: the frozen baseline lacks the
microstructure tables (realized_vol / order_flow / spread_estimate), so the
empirical model would silently degrade to fee-only. We report it as N/A.

Per cell: IS metrics, bootstrap CI, regime-stability, and nested walk-forward OOS
(parallel=False = memory-safe). CPCV is reported as a subsample-stability DESCRIPTOR
only — not a gate. DSR and PBO are intentionally NOT computed: the user dropped them
as gates (memory `validation-no-dsr-pbo`, 2026-06-27) — DSR was mis-specified and PBO
sat at a structural floor. The trust anchor is the nested walk-forward OOS. Net-of-cost
only. Report numbers with full context per Rule 4; cite the WFCV per-fold distribution
and bootstrap CI, never a bare in-sample Sharpe.

Run:
    uv run python scripts/run_cost_revalidation.py --dry-run     # show the plan
    uv run python scripts/run_cost_revalidation.py               # full battery (~30-40 min)
    uv run python scripts/run_cost_revalidation.py --cells B C   # subset
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.regime.rule_based import _compute_adx
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.cpcv import run_cpcv
from src.validation.regime_stability import regime_stability_test
from src.validation.walk_forward import run_walk_forward_cv, DEFAULT_FOLDS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cost_reval")

START, END = "2019-11-01", "2026-06-26"
BASELINE = DB_PATH.parent / "prism.db.pre_lake_baseline"

# Extended WFCV folds: the default 3 (2022/23/24) PLUS 2025 (full year) and 2026 (H1,
# partial — ends at the ~2026-06 data boundary) to use ALL available OOS data. More
# folds = more OOS power for the near-null assessment. Pass via --extended-folds.
EXTENDED_FOLDS = list(DEFAULT_FOLDS) + [
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("2020-01-01", "2025-12-31", "2026-01-01", "2026-06-30"),
]

# Quarterly rolling WFCV folds over 2024-2026 (expanding-window train) to pinpoint the
# TIMING of the 2026-H1 failure: isolated quarter(s) vs a sustained break. Per-quarter
# annualized Sharpe is noisy (~13 weekly obs) — read oos_cagr for the per-quarter
# direction (sign = made/lost money). Pass via --quarterly.
QUARTERLY_FOLDS = [
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-03-31"),
    ("2020-01-01", "2024-03-31", "2024-04-01", "2024-06-30"),
    ("2020-01-01", "2024-06-30", "2024-07-01", "2024-09-30"),
    ("2020-01-01", "2024-09-30", "2024-10-01", "2024-12-31"),
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-03-31"),
    ("2020-01-01", "2025-03-31", "2025-04-01", "2025-06-30"),
    ("2020-01-01", "2025-06-30", "2025-07-01", "2025-09-30"),
    ("2020-01-01", "2025-09-30", "2025-10-01", "2025-12-31"),
    ("2020-01-01", "2025-12-31", "2026-01-01", "2026-03-31"),
    ("2020-01-01", "2026-03-31", "2026-04-01", "2026-06-30"),
]

CELLS = {
    "A_old_flat": {"db": str(BASELINE), "label": "A: old data, flat cost",
                   "kw": {"cost_model": "flat"}},
    "B_new_flat": {"db": str(DB_PATH), "label": "B: new data, flat cost",
                   "kw": {"cost_model": "flat"}},
    "C_new_emp10mm": {"db": str(DB_PATH), "label": "C: new data, empirical @ $10MM + 10%ADV cap",
                      "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                             "participation_cap": 0.10}},
    "C_realized": {"db": str(DB_PATH),
                   "label": "C+RV: new data, empirical @ $10MM, realized vol",
                   "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                          "participation_cap": 0.10, "vol_estimator": "realized"}},
    "C_rv_regime": {"db": str(DB_PATH),
                    "label": "C+RVregime: new data, empirical @ $10MM, RV HMM emission",
                    "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                           "participation_cap": 0.10, "hmm_vol_feature": "realized"}},
    "C_micro_regime": {"db": str(DB_PATH),
                       "label": "C+micro: empirical @ $10MM, vol_of_vol+order_flow HMM emissions",
                       "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                              "participation_cap": 0.10,
                              "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance")}},
    "C_micro_xbook": {"db": str(DB_PATH),
                      "label": "C+micro+xbook: empirical @ $10MM, +cross_asset_corr emission",
                      "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                             "participation_cap": 0.10,
                             "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance",
                                                    "cross_asset_corr")}},
    # Requested-name aliases (identical kw to C_micro_xbook / C_micro_vix). The task
    # spec names these C_corr_regime / C_vix_regime; each adds ONE orthogonal emission
    # on top of the C_micro_regime base (vol_of_vol + order_flow_imbalance).
    "C_corr_regime": {"db": str(DB_PATH),
                      "label": "C_corr_regime: C_micro base + cross_asset_corr emission",
                      "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                             "participation_cap": 0.10,
                             "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance",
                                                    "cross_asset_corr")}},
    "C_vix_regime": {"db": str(DB_PATH),
                     "label": "C_vix_regime: C_micro base + vix_stress macro emission",
                     "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                            "participation_cap": 0.10,
                            "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance",
                                                   "vix_stress")}},
    "C_micro_vix": {"db": str(DB_PATH),
                    "label": "C+micro+vix: empirical @ $10MM, +vix_stress macro emission",
                    "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                           "participation_cap": 0.10,
                           "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance",
                                                  "vix_stress")}},
    "C_micro_pca": {"db": str(DB_PATH),
                    "label": "C+PCA: empirical @ $10MM, base5+4extras -> 5 PCs (per-fold PCA)",
                    "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                           "participation_cap": 0.10,
                           "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance",
                                                  "cross_asset_corr", "vix_stress"),
                           "hmm_pca_components": 5}},
}


def _weekly_metrics(wr: pd.Series) -> dict:
    """Annualized IS metrics from a weekly return series (52 periods/yr)."""
    n = len(wr)
    years = n * 7 / 365
    total = float((1 + wr).prod() - 1)
    cagr = float((1 + total) ** (1 / max(years, 0.01)) - 1)
    equity = (1 + wr).cumprod()
    max_dd = float((equity / equity.cummax() - 1).min())
    sharpe = float(wr.mean() / (wr.std() + 1e-12) * np.sqrt(52))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else float("nan")
    return {"n_weeks": n, "sharpe": sharpe, "cagr": cagr,
            "max_dd": max_dd, "calmar": calmar, "total_ret": total}


def _to_dt(s: pd.Series) -> pd.Series:
    """FeatureStore raw accessors return a STRING/object index — coerce to datetime
    so .resample / .reindex(datetime) work (the pipeline's weekly_returns is already
    DatetimeIndex, but fs.close/fs.ohlcv/fs.parkinson_vol are not)."""
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    return s


def _btc_bh_sharpe(fs: FeatureStore) -> float:
    """BTC buy-and-hold annualized Sharpe over the same window (benchmark context)."""
    close = _to_dt(fs.close("BTC").dropna())
    if close.empty:
        return float("nan")
    wk = close.resample("W-FRI").last().pct_change().dropna()
    return float(wk.mean() / (wk.std() + 1e-12) * np.sqrt(52))


def run_cell(cell_id: str, cell: dict, folds=None) -> dict:
    db = cell["db"]
    out: dict = {"id": cell_id, "label": cell["label"], "db": db, "kw": cell["kw"]}
    if not Path(db).exists():
        log.warning("cell %s: DB %s missing -> skipped", cell_id, db)
        out["status"] = "skipped_no_db"
        return out
    t0 = time.perf_counter()
    store = DataStore(db)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, START, END)
        log.info("cell %s: running pipeline (%s)...", cell_id, cell["kw"])
        res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, **cell["kw"])
        wr = res.weekly_returns.dropna()
        out.update(_weekly_metrics(wr))
        out["period"] = [str(wr.index[0]), str(wr.index[-1])]
        out["btc_bh_sharpe"] = _btc_bh_sharpe(fs)

        # CPCV — subsample-stability DESCRIPTOR only (not a gate; see validation-no-dsr-pbo).
        log.info("cell %s: CPCV (descriptor)...", cell_id)
        cpcv = run_cpcv(wr, cost_per_period=0.0)  # costs already in the pipeline
        out["cpcv_mean_sharpe"] = cpcv["mean_sharpe"]
        out["cpcv_std_sharpe"] = cpcv["std_sharpe"]
        out["cpcv_positive"] = cpcv["positive_paths"]
        out["cpcv_total"] = cpcv["total_paths"]
        out["cpcv_pass_rate"] = cpcv["pass_rate"]

        log.info("cell %s: bootstrap CI...", cell_id)
        boot = sharpe_bootstrap_ci(wr, n_reps=10_000, block_length=6)
        out["boot_point"] = boot["point_sharpe"]
        out["boot_lo"] = boot["ci_lower"]
        out["boot_hi"] = boot["ci_upper"]
        out["boot_pass"] = bool(boot["passed"])

        log.info("cell %s: regime-stability...", cell_id)
        ohlcv = fs.ohlcv("BTC")
        adx_raw = _to_dt(_compute_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"]))
        vol_raw = _to_dt(fs.parkinson_vol("BTC", 30))
        adx = adx_raw.reindex(wr.index, method="ffill")
        vol30 = vol_raw.reindex(wr.index, method="ffill")
        regime = regime_stability_test(wr, vol30, adx)
        out["regime_positive_cells"] = regime["positive_cells"]
        out["regime_eligible_cells"] = regime["eligible_cells"]
        out["regime_pass"] = bool(regime["passed"])
    finally:
        store.close()

    # Walk-forward CV: builds its own FeatureStore per fold; parallel=False = memory-safe.
    log.info("cell %s: walk-forward CV (parallel=False)...", cell_id)
    wf = run_walk_forward_cv(db, DEFAULT_SYMBOLS, folds=folds, base_kwargs=cell["kw"], parallel=False)
    out["wfcv_n_folds"] = len(wf.fold_results)
    out["wfcv_folds_positive"] = int(sum(1 for f in wf.fold_results if f.oos_sharpe > 0))
    out["wfcv_mean_fold_sharpe"] = wf.mean_fold_sharpe
    out["wfcv_pct_positive"] = wf.pct_folds_positive
    out["wfcv_per_fold"] = [
        {"test": [f.test_start, f.test_end], "oos_sharpe": f.oos_sharpe,
         "oos_cagr": f.oos_cagr, "oos_max_dd": f.oos_max_dd}
        for f in wf.fold_results
    ]
    out["status"] = "ok"
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    log.info("cell %s: done in %.0fs", cell_id, out["elapsed_s"])
    return out


def _fmt(v, spec=".3f"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return format(v, spec)


def write_markdown(results: list[dict], path: Path) -> None:
    by_id = {r["id"]: r for r in results}
    rows = [
        ("IS ann. Sharpe", "sharpe", ".3f"),
        ("CAGR", "cagr", "+.1%"),
        ("Max drawdown", "max_dd", "+.1%"),
        ("Calmar", "calmar", ".2f"),
        ("BTC B&H Sharpe", "btc_bh_sharpe", ".3f"),
        ("CPCV mean Sharpe (descriptor)", "cpcv_mean_sharpe", ".3f"),
        ("CPCV %positive (descriptor)", "cpcv_pass_rate", ".0%"),
        ("Bootstrap 95% lower", "boot_lo", ".3f"),
        ("Regime cells + (≥3/4 pass)", "regime_positive_cells", "d"),
        ("WFCV OOS folds + (trust anchor)", "wfcv_folds_positive", "d"),
        ("WFCV OOS mean fold Sharpe", "wfcv_mean_fold_sharpe", ".3f"),
    ]
    order = ["A_old_flat", "B_new_flat", "C_new_emp10mm", "C_realized", "C_rv_regime", "C_micro_regime", "C_corr_regime", "C_vix_regime", "C_micro_xbook", "C_micro_vix", "C_micro_pca"]
    present = [cid for cid in order if cid in by_id]
    lines = ["# PRISM Cost Re-Validation — Before/After", "",
             "_Generated by scripts/run_cost_revalidation.py. Net-of-cost, in-sample"
             " unless marked OOS (WFCV). Period 2019-11→2026-06._", ""]
    # header
    head = "| Metric | " + " | ".join(by_id[c]["label"] for c in present) + " |"
    sep = "|---|" + "|".join(["--:"] * len(present)) + "|"
    lines += [head, sep]
    for name, key, spec in rows:
        cells = []
        for c in present:
            v = by_id[c].get(key)
            if isinstance(v, (int,)) and spec == "d":
                cells.append(str(v))
            else:
                cells.append(_fmt(v, spec))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "**Deltas:** Δ(B−A)=data-swap effect · Δ(C−B)=cost-model effect "
              "(empirical can only LOWER returns — by construction).",
              "", "**Missing cell:** old-data × empirical = **N/A** (baseline lacks "
              "realized_vol/order_flow/spread_estimate). Three feasible cells, not four.", ""]
    path.write_text("\n".join(lines))
    log.info("wrote %s", path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cells", nargs="+", default=list(CELLS),
                    choices=list(CELLS), help="subset of cells to run")
    ap.add_argument("--out-json", default="docs/presentation/2026-06-27-cost-revalidation.json")
    ap.add_argument("--out-md", default="docs/presentation/2026-06-27-cost-revalidation.md")
    ap.add_argument("--extended-folds", action="store_true",
                    help="add 2025 (full) + 2026 (H1) WFCV folds to the default 2022/23/24")
    args = ap.parse_args()

    if args.dry_run:
        for cid in args.cells:
            c = CELLS[cid]
            print(f"{cid:16s} {c['label']:48s} db_exists={Path(c['db']).exists()}  kw={c['kw']}")
        return 0

    results = []
    _folds = EXTENDED_FOLDS if args.extended_folds else None
    if _folds:
        log.info("WFCV using EXTENDED folds (5): 2022/23/24/25/26-H1")
    for cid in args.cells:                       # SEQUENTIAL — one heavy backtest at a time
        log.info("=== cell %s ===", cid)
        try:
            results.append(run_cell(cid, CELLS[cid], folds=_folds))
        except Exception as e:                   # one cell failing must not kill the rest
            log.exception("cell %s FAILED: %s", cid, e)
            results.append({"id": cid, "label": CELLS[cid]["label"], "status": "error",
                            "error": repr(e)})

    Path(args.out_json).write_text(json.dumps(results, indent=2, default=str))
    log.info("wrote %s", args.out_json)
    write_markdown(results, Path(args.out_md))
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
