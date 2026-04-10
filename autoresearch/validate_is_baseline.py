"""IS-only full validation suite — single pipeline run, all four gates.

Run once to establish the 10-asset baseline before autoresearch begins.
Not part of the standard autoresearch loop — manual execution only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.combiner import compute_net_forecast_v4
from src.portfolio.constructor import apply_granularity_filter, compute_target_weights
from src.portfolio.conviction import compute_conviction
from src.regime.blender import RegimeBlender
from src.regime.bocpd import compute_bocpd
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.rule_based import RuleBasedClassifier, _compute_adx
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.books.tf import TFBook
from src.signals.ic_weighting import compute_book_weights
from src.validation.cpcv import run_cpcv
from src.validation.dsr import deflated_sharpe_ratio
from src.validation.pbo import compute_pbo
from src.validation.regime_stability import regime_stability_test

IS_FRACTION = 0.80
NAV = 20_000
COST_PER_TURNOVER = 0.0012
PERIODS_PER_YEAR = 52.0
_BOOK_IC_HORIZONS: dict[str, int] = {"tf": 5, "ct": 21, "fc": 7}


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _ann_sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n = len(r) / PERIODS_PER_YEAR
    c = float(np.exp(np.sum(r)))
    return float(c ** (1.0 / n) - 1.0) if c > 0 and n > 0 else 0.0


def _mdd(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    return float(np.min(cum / np.maximum.accumulate(cum) - 1.0))


def _vol(r: np.ndarray) -> float:
    return float(np.std(r) * np.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 else 0.0


def _sortino(r: np.ndarray, mar: float = 0.0) -> float:
    exc = r - mar
    ds = exc[exc < 0]
    if len(ds) < 2:
        return 99.0
    return float(np.mean(exc) / np.std(ds, ddof=1) * np.sqrt(PERIODS_PER_YEAR))


def _full_period_ic(scores: pd.DataFrame, close_panel: pd.DataFrame, horizon: int) -> float:
    fwd = close_panel.pct_change(horizon).shift(-horizon)
    ics: list[float] = []
    for sym in scores.columns:
        if sym not in fwd.columns:
            continue
        s = scores[sym].dropna()
        f = fwd[sym].reindex(s.index).dropna()
        common = s.index.intersection(f.index)
        if len(common) < 30:
            continue
        rho, _ = spearmanr(s.loc[common], f.loc[common])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    store = DataStore(DB_PATH)
    try:
        # IS date range — mirrors evaluate_portfolio.py exactly
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        all_dates = sorted(ohlcv.index.unique())
        cut = int(len(all_dates) * IS_FRACTION)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end   = str(all_dates[cut].date()) if hasattr(all_dates[cut], "date") else str(all_dates[cut])

        print(f"IS period : {is_start} to {is_end}")
        print(f"Universe  : {DEFAULT_SYMBOLS}")
        print(f"N assets  : {len(DEFAULT_SYMBOLS)}\n")

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        symbols = list(DEFAULT_SYMBOLS)

        # ── Single pipeline run ────────────────────────────────────────────
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }
        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post, _ = RegimeHMM(n_restarts=5).fit_predict(features)
        blended = RegimeBlender().blend_v4(rule_states, hmm_post.reindex(rule_states.index))
        close_panel = fs.price_panel()
        per_book_ic = {
            b: _full_period_ic(book_scores[b], close_panel, _BOOK_IC_HORIZONS[b])
            for b in ("tf", "ct", "fc")
        }
        ic_weights = compute_book_weights(per_book_ic)
        btc_ret = fs.log_returns("BTC", 1)
        bocpd_pi = compute_bocpd(btc_ret, hazard_lambda=1.0 / 252)
        net_forecast = compute_net_forecast_v4(
            book_scores, blended, bocpd_pi_t=bocpd_pi, ic_book_weights=ic_weights,
        )
        conviction = compute_conviction(net_forecast, blended, fs)

        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
        dates = net_forecast.index[100:]
        rebal_dates = dates[::7]

        weekly_rets: list[float] = []
        prev_weights: dict | None = None

        for i, dt in enumerate(rebal_dates[:-1]):
            ndt = rebal_dates[i + 1]
            vol_t = pd.Series({
                sym: (
                    fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                    if dt in fs.parkinson_vol(sym, 21).index else 0.5
                )
                for sym in symbols
            })
            exp = blended.loc[dt, "exposure_scalar"] if dt in blended.index else 0.7
            di = returns_panel.index.searchsorted(dt)
            if di >= 30:
                tail = returns_panel.iloc[di - 30:di].dropna(axis=1, how="all").dropna()
                if tail.shape[1] >= 2:
                    cm = tail.corr().values.copy()
                    np.fill_diagonal(cm, 0)
                    nn = cm.shape[0]
                    avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                else:
                    avg_corr = 0.5
            else:
                avg_corr = 0.5

            tw = compute_target_weights(
                net_forecast.loc[dt], conviction.loc[dt], vol_t,
                nav=NAV, exposure_scalar=exp, avg_correlation=avg_corr,
            )
            tw = apply_granularity_filter(tw, NAV)

            if prev_weights is not None:
                if max(abs(tw.get(s, 0) - prev_weights.get(s, 0)) for s in symbols) < 0.02:
                    aw = prev_weights
                    cost = 0.0
                else:
                    aw = tw
                    to = sum(abs(tw.get(s, 0) - prev_weights.get(s, 0)) for s in symbols) / 2
                    cost = to * COST_PER_TURNOVER
            else:
                aw = tw
                to = tw.abs().sum() / 2
                cost = to * COST_PER_TURNOVER

            mask = (returns_panel.index > dt) & (returns_panel.index <= ndt)
            pr = returns_panel.loc[mask]
            if pr.empty:
                weekly_rets.append(0.0)
                prev_weights = aw
                continue
            pt = pr.sum()
            weekly_rets.append(sum(aw.get(s, 0) * pt.get(s, 0) for s in symbols) - cost)
            prev_weights = aw

        wr = pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return")
        ra = wr.values.astype(float)

    finally:
        store.close()

    # ── IS Backtest Metrics ────────────────────────────────────────────────
    sharpe  = _ann_sharpe(ra)
    cagr    = _cagr(ra)
    mdd     = _mdd(ra)
    vol     = _vol(ra)
    calmar  = cagr / abs(mdd) if abs(mdd) > 1e-9 else 0.0
    sortino = _sortino(ra)

    print("=" * 62)
    print("IS BACKTEST — 10-asset baseline (costs 12 bps rt, IS-only)")
    print("=" * 62)
    print(f"  Sharpe (ann)  : {sharpe:+.4f}")
    print(f"  CAGR          : {cagr:.1%}")
    print(f"  Max Drawdown  : {mdd:.1%}")
    print(f"  Realized Vol  : {vol:.1%}  (target 15%)")
    print(f"  Calmar        : {calmar:.4f}")
    print(f"  Sortino       : {sortino:.4f}")
    print(f"  N weeks       : {len(ra)}")
    print(f"\n  Book ICs (full-period Spearman):")
    for b, ic in per_book_ic.items():
        print(f"    {b.upper():3s}: {ic:+.4f}")

    # ── Gate 1: CPCV ──────────────────────────────────────────────────────
    cpcv = run_cpcv(wr, cost_per_period=0.0)
    print(f"\n{'=' * 62}")
    print("GATE 1 — CPCV (N=6, k=2, purge=1wk, embargo=2wk)")
    print("=" * 62)
    print(f"  Positive paths : {cpcv['positive_paths']}/{cpcv['total_paths']}  ({cpcv['pass_rate']:.0%})")
    print(f"  Mean OOS Sharpe: {cpcv['mean_sharpe']:+.4f} +/- {cpcv['std_sharpe']:.4f}")
    print(f"  GATE: {'PASS' if cpcv['passed'] else 'FAIL'}  (threshold >=60%)")

    # ── Gate 2: PBO ───────────────────────────────────────────────────────
    pbo_r = compute_pbo(cpcv["path_sharpes"])
    print(f"\n{'=' * 62}")
    print("GATE 2 — PBO (CSCV, S=8)")
    print("=" * 62)
    print(f"  PBO statistic  : {pbo_r['pbo']:.4f}")
    print(f"  GATE: {'PASS' if pbo_r['passed'] else 'FAIL'}  (threshold <0.30)")

    # ── Gate 3: DSR ───────────────────────────────────────────────────────
    dsr_r = deflated_sharpe_ratio(
        observed_sharpe=cpcv["mean_sharpe"],
        n_trials=1,
        n_obs=len(ra),
        sharpe_std=cpcv["std_sharpe"],
    )
    print(f"\n{'=' * 62}")
    print("GATE 3 — DSR (Deflated Sharpe Ratio, trials=1)")
    print("=" * 62)
    print(f"  Observed Sharpe: {cpcv['mean_sharpe']:+.4f}")
    print(f"  E[max SR] null : {dsr_r['expected_max_sharpe']:+.4f}")
    print(f"  Deflated Sharpe: {dsr_r['deflated_sharpe']:+.4f}")
    print(f"  p-value        : {dsr_r['p_value']:.6f}")
    print(f"  GATE: {'PASS' if dsr_r['passed'] else 'FAIL'}  (threshold p<0.05)")

    # ── Gate 4: Regime Stability ───────────────────────────────────────────
    store2 = DataStore(DB_PATH)
    try:
        fs2 = FeatureStore(store2, DEFAULT_SYMBOLS, is_start, is_end)
        ohlcv_btc = fs2.ohlcv("BTC")
        adx   = _compute_adx(ohlcv_btc["high"], ohlcv_btc["low"], ohlcv_btc["close"])
        vol30 = fs2.parkinson_vol("BTC", 30)
    finally:
        store2.close()

    reg_r = regime_stability_test(
        wr,
        vol30.reindex(wr.index, method="ffill"),
        adx.reindex(wr.index, method="ffill"),
    )
    print(f"\n{'=' * 62}")
    print("GATE 4 — Regime Stability (2x2: vol x trend)")
    print("=" * 62)
    for name, cell in reg_r["cells"].items():
        if cell.get("skipped"):
            print(f"  {name:32s}: SKIPPED (n={cell['n_obs']})")
        else:
            status = "PASS" if cell["passed"] else "FAIL"
            print(f"  {name:32s}: Sharpe={cell['sharpe']:+.3f}  n={cell['n_obs']:3d}  [{status}]")
    print(f"  Positive cells : {reg_r['positive_cells']}/{reg_r['eligible_cells']}")
    print(f"  GATE: {'PASS' if reg_r['passed'] else 'FAIL'}  (threshold >=3/4)")

    # ── Summary ───────────────────────────────────────────────────────────
    gates = [
        ("CPCV",             cpcv["passed"]),
        ("PBO",              pbo_r["passed"]),
        ("DSR",              dsr_r["passed"]),
        ("Regime Stability", reg_r["passed"]),
    ]
    n_pass = sum(p for _, p in gates)
    print(f"\n{'=' * 62}")
    print("VALIDATION GATE SUMMARY — 10-asset IS baseline")
    print("=" * 62)
    for name, passed in gates:
        print(f"  {name:20s}: {'PASS' if passed else 'FAIL'}")
    print(f"\n  {n_pass}/4 gates passing")
    print(f"\n  This is the locked 10-asset baseline. All future autoresearch")
    print(f"  sessions iterate from these numbers.")


if __name__ == "__main__":
    main()
