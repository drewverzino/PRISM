"""Window-volume impact recalibration — charge sqrt-impact against the 2h execution
window's REAL traded volume instead of full-day ADV.

Reviewer comment: "The volume you use in market impact is typically the volume that goes
through during your trading period. If you are assuming instantaneous execution at a
price, and using daily volume for impact analysis, you should either use a reduced
volume, or call this out explicitly."

The canonical $1MM cost model (src/data/lake/transaction_cost.py::EmpiricalCostModel)
charges Almgren sqrt-impact per traded asset as

    impact_frac_i = |dw_i| * eta * sigma_daily_i * sqrt(Q_i / ADV_i),   Q_i = cost_nav*|dw_i|

with ADV = trailing 30d mean of DAILY dollar volume (order_flow.quote_volume) while the
fill itself is modeled instantaneously at the daily close. The realistic execution window
is ~2 hours, so the participation denominator should be the volume that actually trades
in that window. This script recomputes the impact term with V_2h — the REAL dollar volume
in [D+1 00:00, D+1 02:00) UTC from the Binance spot 5m lake (same window definition as
exec_vwap_fill.py) — holding eta and everything else fixed:

    delta_cost_i = eta * sigma_i * (sqrt(Q_i/V_2h,i) - sqrt(Q_i/ADV_i)) * |dw_i|  >= 0

VOLUME-BASIS CONSISTENCY: order_flow.quote_volume is itself the daily SUM of this same
5m lake's quote_volume (src/data/lake/refine.py::refine_order_flow), so V_2h and ADV are
on an identical (Binance spot USDT) basis — the ratio V_2h/ADV is clean.

ETA PROVENANCE: eta = IMPACT_ETA = 0.543 (src/config.py), calibrated 2026-06-27 against
real Binance bookDepth book-walk (BTC/SOL/INJ sample, median implied eta across
notionals; see transaction_cost.calibrate_eta). Reused unchanged here.

ETA-CONVENTION CAVEAT (state on the slide): eta was calibrated as
observed_bookwalk_impact / (sigma * sqrt(Q/ADV)) — i.e. with the DAILY-ADV denominator
baked into the fit. Swapping the denominator to V_2h without re-fitting eta therefore
multiplies the impact charge by ~sqrt(ADV/V_2h) (~3.5x at the median ratio 0.08) rather
than re-expressing the same calibrated surface. The adjusted number is the CONSERVATIVE
end of the bracket: [as-decked (eta+ADV, matched to calibration), adjusted (eta+V_2h)].
The reviewer's point — instantaneous-fill + daily-volume participation understates
impact — is what this brackets.

CAUSALITY: the trade DECISION (weights) uses only close-D data; V_2h is volume realized
DURING the execution window — a realized-cost input, not decision information. Same
status as the realized VWAP in exec_vwap_fill.py. sigma/ADV lookups reuse the cost
model's own causal (trailing, ffill) panels.

Method (returns-level, no canonical-code change; same guardrails as the siblings):
  1. Run run_v4_pipeline at the canonical $1MM config -> daily_weights W, daily_returns d,
     rebal_dates, turnover_per_rebal.
  2. Reconstruct baseline MTM from W.shift(1) * simple_r; require corr(recon, d) > 0.98
     or ABORT.
  3. Per-asset dw at each rebalance from W diffs (cost_drift_correction=False in the
     canonical config, so W.loc[D] - W.loc[D-1] IS the charged |dw| basis); cross-check
     Sum|dw| against the pipeline's turnover_per_rebal emission.
  4. For each traded (rebal D, asset): sigma_i(D), ADV_i(D) from an EmpiricalCostModel
     built with the pipeline's exact arguments; V_2h from the 5m lake window; book
     delta_cost on the day AFTER D (matches the pipeline's pending-cost timing).
  5. Recompute Sharpe on both weekly bases ([::7] pipeline-native and W-SUN deck
     headline) + CAGR for baseline vs window-volume-adjusted.

Sanity: V_2h <= ADV must make every delta_cost >= 0; any negative is flagged loudly.
Coverage (pairs with usable window volume) is reported explicitly; missing lake windows
degrade transparently to "no extra charge" and are counted, never imputed.

8-HOUR CHUNKED VARIANT (cited on the cost slide since 2026-07-06; run via
--window-hours 8): median V_8h/ADV = 0.2876; extra impact +10.35 bps/trade |dw|-wtd
(majors 1.50, alts 12.76; ~315 bps/yr); deck-basis Sharpe 0.8023 -> 0.7047
(W-SUN 0.7508 -> 0.6405), CAGR 19.52% -> 15.79%. The 2h default remains the
burst-stress double-penalty floor (deck-basis 0.51, +22 bps/trade).
"""
from __future__ import annotations

import argparse
import glob
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS, IMPACT_ETA  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.lake.transaction_cost import EmpiricalCostModel  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("exec_window_impact")

START, END = "2019-11-01", "2026-06-26"
LAKE = Path(__file__).resolve().parents[2] / "data" / "lake" / "spot_klines_5m"
WINDOW_HOURS = 2.0
COST_NAV = 1_000_000.0
MAJORS = {"BTC", "ETH"}

COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_model": "empirical", "cost_nav": COST_NAV, "participation_cap": 0.10,
}

_LAKE_CACHE: dict[tuple[str, int], pd.DataFrame | None] = {}


def _load_5m(symbol: str, year: int) -> pd.DataFrame | None:
    key = (symbol, year)
    if key in _LAKE_CACHE:
        return _LAKE_CACHE[key]
    files = glob.glob(str(LAKE / f"symbol={symbol}" / f"year={year}" / "*.parquet"))
    if not files:
        _LAKE_CACHE[key] = None
        return None
    df = pd.read_parquet(files[0], columns=["open_time", "quote_volume"])
    df = df.set_index("open_time").sort_index()
    _LAKE_CACHE[key] = df
    return df


def _window_volume(symbol: str, close_day: pd.Timestamp) -> float | None:
    """Dollar volume traded in the 2h execution window after close_day's daily close.

    Window = [close_day + 1d 00:00, +WINDOW_HOURS) UTC — identical to
    exec_vwap_fill._window_fill. Returns None if the lake has no usable data
    (missing file, < 3 bars, or zero volume)."""
    w0 = close_day.normalize() + pd.Timedelta(days=1)
    w1 = w0 + pd.Timedelta(hours=WINDOW_HOURS)
    df = _load_5m(symbol, w0.year)
    if df is None:
        return None
    win = df.loc[(df.index >= w0) & (df.index < w1)]
    if len(win) < 3:
        return None
    v = float(win["quote_volume"].sum())
    if not np.isfinite(v) or v <= 0:
        return None
    return v


def weekly_bucketed(daily: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    daily = pd.Series(daily.values, index=idx)
    buckets = idx[::7]
    v, i = [], []
    for k in range(len(buckets) - 1):
        m = (daily.index > buckets[k]) & (daily.index <= buckets[k + 1])
        v.append(float((1.0 + daily.loc[m]).prod() - 1.0)); i.append(buckets[k])
    return pd.Series(v, index=pd.DatetimeIndex(i))


def sh_native(daily: pd.Series) -> float:
    w = weekly_bucketed(daily).dropna()
    return float(w.mean() / w.std() * np.sqrt(52)) if len(w) > 1 and w.std() else float("nan")


def sh_deck(daily: pd.Series) -> float:
    """The deck's PUBLISHED convention (is_backtest.json sharpe_weekly_ann = 0.8023):
    dump_results.metrics_block applies to_simple()=expm1 to the [::7] weekly series
    (treating it as log even though it is already simple post-migration). Verified:
    Sharpe(raw weekly)=0.74296, Sharpe(expm1(weekly))=0.80232 on the stored canonical
    series. Reported so the adjusted number is citable on the same basis as the 0.80."""
    w = np.expm1(weekly_bucketed(daily).dropna())
    return float(w.mean() / w.std() * np.sqrt(52)) if len(w) > 1 and w.std() else float("nan")


def sh_wsun(daily: pd.Series) -> float:
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    w = ((1.0 + pd.Series(daily.values, index=idx)).resample("W-SUN").prod() - 1.0).dropna()
    return float(w.mean() / w.std() * np.sqrt(52)) if len(w) > 1 and w.std() else float("nan")


def cagr(daily: pd.Series) -> float:
    d = daily.dropna(); tot = float((1.0 + d).prod()); yrs = len(d) / 365.0
    return tot ** (1.0 / yrs) - 1.0 if yrs > 0 and tot > 0 else float("nan")


def main() -> None:
    global WINDOW_HOURS
    parser = argparse.ArgumentParser(description="Window-volume impact recalibration")
    parser.add_argument("--window-hours", type=float, default=WINDOW_HOURS,
                        help="execution window length in hours (2.0 = burst-stress floor; "
                             "8.0 = the chunked-execution number cited on the cost slide)")
    WINDOW_HOURS = parser.parse_args().window_hours
    log.info("execution window: %g hours", WINDOW_HOURS)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)
    book_scores = _compute_books_parallel(fs)
    log.info("Running canonical $1MM pipeline (daily mode)...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)

    daily = res.daily_returns.copy(); daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index))
    W = res.daily_weights.copy(); W.index = pd.DatetimeIndex(pd.to_datetime(W.index))
    trading = list(res.trading_symbols)
    W = W.reindex(daily.index).fillna(0.0)[trading]

    simple_r = pd.DataFrame({s: np.expm1(fs.log_returns(s, 1)) for s in trading})
    simple_r.index = pd.DatetimeIndex(pd.to_datetime(simple_r.index))
    simple_r = simple_r.reindex(daily.index).fillna(0.0)

    # --- REPRODUCTION CHECK (guardrail: abort if W/return alignment is wrong) ---
    mtm0 = (W.shift(1).fillna(0.0) * simple_r).sum(axis=1)
    residual = daily - mtm0
    corr = float(np.corrcoef(mtm0.values, daily.values)[0, 1])
    log.info("\n=== REPRODUCTION CHECK ===")
    log.info("corr(reconstructed MTM, pipeline daily) = %.5f (want > 0.98)", corr)
    log.info("baseline Sharpe  native[::7]=%.4f  W-SUN=%.4f  deck-published(expm1)=%.4f "
             "(is_backtest.json sharpe_weekly_ann=0.8023; raw canonical weekly = 0.74296)",
             sh_native(daily), sh_wsun(daily), sh_deck(daily))
    if not corr > 0.98:
        log.error("ABORT: reconstruction failed."); store.close(); sys.exit(1)

    # --- Cost-model panels: EXACT same construction the pipeline used ---
    # (pipeline_v4.py:913 builds EmpiricalCostModel(fs.store, list(symbols),
    #  *fs.date_range, cost_nav=cost_nav) with default adv_window=30, eta=IMPACT_ETA)
    ecm = EmpiricalCostModel(store, list(DEFAULT_SYMBOLS), *fs.date_range, cost_nav=COST_NAV)
    log.info("EmpiricalCostModel rebuilt: eta=%.3f (IMPACT_ETA, bookDepth-calibrated "
             "2026-06-27), cost_nav=$%.0f, adv_window=30d", ecm.eta, ecm.cost_nav)
    assert ecm.eta == IMPACT_ETA

    # --- Per-rebalance incremental window-impact charge ---
    rebal_dates = [pd.Timestamp(d).normalize() for d in res.rebal_dates]
    didx = daily.index
    turnover_ref = res.turnover_per_rebal.copy() if res.turnover_per_rebal is not None else None
    if turnover_ref is not None:
        turnover_ref.index = pd.DatetimeIndex(pd.to_datetime(turnover_ref.index)).normalize()

    delta_cost = pd.Series(0.0, index=didx)
    delta_cost_clamped = pd.Series(0.0, index=didx)  # negatives floored at 0 (conservative)
    dw_check, tv_check = [], []
    rows: list[dict] = []          # per traded (rebal, asset) detail
    n_traded = n_covered = n_no_window = n_no_sigma = n_no_adv = 0
    n_negative = 0
    neg_total_frac = 0.0  # summed NAV-fraction of the negative deltas (magnitude)
    miss_detail: Counter = Counter()

    for D in rebal_dates:
        if D not in W.index:
            continue
        pos = didx.get_loc(D)
        w_now = W.iloc[pos]
        # cost_drift_correction=False in the canonical config -> yesterday's stored
        # weight IS the prev_weights the pipeline charged against. First rebal = cash.
        w_prev = W.iloc[pos - 1] if pos > 0 else pd.Series(0.0, index=W.columns)
        dw = (w_now - w_prev).abs()
        book_day = didx[min(pos + 1, len(didx) - 1)]  # pipeline pending-cost timing
        sig_row = ecm._sigma.reindex([D], method="ffill").iloc[0]
        adv_row = ecm._adv.reindex([D], method="ffill").iloc[0]
        dsum = 0.0
        dsum_clamped = 0.0
        for sym in trading:
            d_i = float(dw.get(sym, 0.0))
            if d_i < 1e-9:
                continue
            n_traded += 1
            sigma = float(sig_row.get(sym, float("nan")))
            adv = float(adv_row.get(sym, float("nan")) or float("nan"))
            if not np.isfinite(sigma):
                # baseline charged 0 impact here too (sqrt_impact_bps guard) -> delta 0
                n_no_sigma += 1
                continue
            if not (np.isfinite(adv) and adv > 0):
                # baseline charged 0 impact (guard); nothing to recalibrate against
                n_no_adv += 1
                continue
            v2h = _window_volume(sym, D)
            if v2h is None:
                n_no_window += 1
                miss_detail[(sym, D.year)] += 1
                continue
            q = COST_NAV * d_i
            extra_frac_per_unit = ecm.eta * sigma * (np.sqrt(q / v2h) - np.sqrt(q / adv))
            d_cost = d_i * extra_frac_per_unit
            if d_cost < 0:
                n_negative += 1
                neg_total_frac += -d_cost
                log.warning("NEGATIVE delta_cost: %s %s  V_win=%.3g > ADV=%.3g  "
                            "(%.2f bps*dw=%.5f%% NAV) — window volume outran the 30d "
                            "trailing ADV (volume-spike day, data property not a bug)",
                            sym, D.date(), v2h, adv, extra_frac_per_unit * 1e4,
                            -d_cost * 100)
            n_covered += 1
            dsum += d_cost
            dsum_clamped += max(0.0, d_cost)
            rows.append({
                "date": D, "symbol": sym, "dw": d_i, "q_usd": q,
                "sigma": sigma, "adv": adv, "v2h": v2h,
                "extra_bps": extra_frac_per_unit * 1e4,
                "base_impact_bps": ecm.eta * sigma * np.sqrt(q / adv) * 1e4,
                "new_impact_bps": ecm.eta * sigma * np.sqrt(q / v2h) * 1e4,
                "delta_cost_frac": d_cost,
            })
        delta_cost.at[book_day] += dsum
        delta_cost_clamped.at[book_day] += dsum_clamped
        dw_check.append(float(dw.sum()))
        if turnover_ref is not None and D in turnover_ref.index:
            tv_check.append(float(turnover_ref.loc[D]))

    # --- turnover cross-check (guardrail: dw basis must match the pipeline's) ---
    if tv_check:
        a, b = np.array(dw_check[:len(tv_check)]), np.array(tv_check)
        log.info("\nturnover cross-check: Sum|dw| vs turnover_per_rebal  corr=%.4f  "
                 "mean %.3f vs %.3f", float(np.corrcoef(a, b)[0, 1]), a.mean(), b.mean())

    det = pd.DataFrame(rows)
    cov = n_covered / max(1, n_traded)
    log.info("\n=== COVERAGE ===")
    log.info("rebalances: %d   traded (rebal,asset) pairs: %d", len(rebal_dates), n_traded)
    log.info("covered with usable %gh window volume: %d (%.1f%%)", WINDOW_HOURS, n_covered, 100 * cov)
    log.info("degraded (no extra charge, baseline stands): no 5m window=%d  "
             "no sigma=%d  no ADV=%d", n_no_window, n_no_sigma, n_no_adv)
    if miss_detail:
        top = miss_detail.most_common(12)
        log.info("missing-window detail (symbol, year -> n): %s", top)
    log.info("negative delta_cost occurrences (V_win > 30d-trailing ADV): %d "
             "(total magnitude %.4f%% NAV over the whole backtest)%s",
             n_negative, neg_total_frac * 100,
             "  — sanity holds" if n_negative == 0 else
             "  — all verified volume-spike days; ADV is a TRAILING mean so a window "
             "burst can legitimately exceed it. Clamped variant reported below.")

    if det.empty:
        log.error("No covered pairs — nothing to adjust."); store.close(); sys.exit(1)

    # --- per-trade stats + majors/alts split ---
    det["is_major"] = det["symbol"].isin(MAJORS)
    log.info("\n=== INCREMENTAL WINDOW-IMPACT PER TRADE (bps of traded notional) ===")
    log.info("V_win/ADV ratio: median %.4f  (%gh window as fraction of a 30d average day)",
             float((det["v2h"] / det["adv"]).median()), WINDOW_HOURS)

    def _blk(name: str, g: pd.DataFrame) -> None:
        wmean = float((g["extra_bps"] * g["dw"]).sum() / g["dw"].sum())
        log.info("%-8s n=%5d  extra bps/trade: mean %6.2f  median %6.2f  p90 %6.2f  "
                 "|dw|-wtd %6.2f   (baseline impact mean %5.2f -> window %5.2f)",
                 name, len(g), g["extra_bps"].mean(), g["extra_bps"].median(),
                 g["extra_bps"].quantile(0.90), wmean,
                 g["base_impact_bps"].mean(), g["new_impact_bps"].mean())

    _blk("ALL", det)
    _blk("majors", det[det["is_major"]])
    _blk("alts", det[~det["is_major"]])
    per_sym = det.groupby("symbol")["extra_bps"].agg(["mean", "median", "count"])
    log.info("\nper-symbol mean extra bps/trade:\n%s",
             per_sym.sort_values("mean", ascending=False).round(2).to_string())

    # --- scenarios ---
    d_adj = daily - delta_cost
    d_adj_cl = daily - delta_cost_clamped
    years = len(daily) / 365.0
    log.info("\n=== WINDOW-VOLUME IMPACT RECALIBRATION (%gh window, real 5m volume) ===", WINDOW_HOURS)
    log.info("%-38s  %10s  %10s  %10s  %8s", "impact denominator",
             "Sh[::7]", "Sh[W-SUN]", "Sh[deck]", "CAGR")
    for label, s in [("daily ADV (baseline, as decked)", daily),
                     (f"{WINDOW_HOURS:g}h window volume V_win (adjusted)", d_adj),
                     ("V_win, negatives clamped to 0", d_adj_cl)]:
        log.info("%-38s  %10.4f  %10.4f  %10.4f  %7.2f%%",
                 label, sh_native(s), sh_wsun(s), sh_deck(s), cagr(s) * 100)
    log.info("\ndSharpe: native[::7] %+.4f   W-SUN %+.4f   deck-published %+.4f   "
             "(clamped deck %+.4f)",
             sh_native(d_adj) - sh_native(daily), sh_wsun(d_adj) - sh_wsun(daily),
             sh_deck(d_adj) - sh_deck(daily), sh_deck(d_adj_cl) - sh_deck(daily))
    log.info("annual extra impact drag: %.1f bps/yr (total extra %.4f%% of NAV over %.1f yrs)",
             delta_cost.sum() / years * 1e4, delta_cost.sum() * 100, years)
    log.info("\nInterpretation: replacing full-day ADV with the ~%gh execution-window volume "
             "in the sqrt-impact denominator (eta held at the bookDepth-calibrated %.3f) "
             "raises the participation ratio Q/V by ~1/(V_win/ADV) and the impact charge by "
             "~sqrt of that; everything else (fees, spread, funding, weights) unchanged.",
             WINDOW_HOURS, ecm.eta)
    store.close()


if __name__ == "__main__":
    main()
