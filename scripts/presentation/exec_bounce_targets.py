#!/usr/bin/env python
"""Bid-ask-bounce robustness of the deck's headline cross-sectional stat (Q5-Q1 spread).

Reviewer comment: last-trade close-to-close forward returns embed bid-ask bounce, which
can inflate short-horizon cross-sectional stats — especially on wide-spread alts. If the
execution assumption is an aggregate (e.g. VWAP), the *target* should be a similar aggregate.

Baseline methodology is replicated VERBATIM from scripts/presentation/dump_stats.py
(section 2, "Net-forecast quintile monotonicity"), which produced the deck's Q5-Q1 numbers:
  - net forecast = run_v4_pipeline(COMBINED_E2_BV26).net_forecast (canonical $1MM config)
  - target       = simple forward 7d return, expm1(forward_returns(log_ret_panel, 7))
                   i.e. close_t -> close_{t+7}
  - per-date quintiles: drop |s|<=1e-12, require >=10 assets, qcut on rank, per-date
    quintile means, Q5-Q1 spread series, Newey-West t with lags=7 (ic_diagnostics.nw_tstat)

GUARDRAIL: the baseline block must reproduce the stored stats_suite.json monotonicity
numbers (Q5-Q1 mean and t_NW) before any variant is trusted; otherwise ABORT (exit 1).
Provenance note: the deck text says "+1.18%/7d, t=+2.85"; the committed data file behind
the deck (docs/presentation/data/stats_suite.json @ HEAD) says +1.298%/7d, t=+2.96
(n=2395). The deck text is one regeneration stale relative to its own data file — we
compare against BOTH and report the deltas.

Variants change ONLY the target return definition (forecasts, dates, NW lags identical):
  (a) next-open -> next-open:  open_{t+1} -> open_{t+8}  (ohlcv_spot daily opens).
      Both endpoints are strictly AFTER the decision close_t (a daily bar labeled t spans
      [t 00:00, t+1 00:00) UTC, so open_{t+1} is the first print after close_t) — causal,
      and the entry price is no longer the same close print the forecast conditions on.
  (b) 2h-window VWAP -> VWAP from the 5m Binance lake, window as in exec_vwap_fill.py:
      [close-day + 1d 00:00 UTC, +2h), VWAP = sum(close*quote_vol)/sum(quote_vol),
      >=3 bars required. Entry window follows close_t; exit window follows close_{t+7}.
      Coverage is reported per symbol; dates with <10 valid assets are dropped (same
      threshold the baseline applies) — never imputed.

Splits: all 18 assets (quintiles); alts-only = 15 ex-{BTC,ETH,SOL} (quintiles, 3/bucket);
majors {BTC,ETH,SOL} cannot form quintiles — reported as per-date top-minus-bottom
forecast rank (T-B), clearly labeled as a different (coarser) statistic.

Shift convention: all forward shifts are POSITIONAL on the shared panel index (identical
to forward_returns' rolling(h).shift(-h) row semantics in the baseline). Calendar gaps
>1 day between consecutive rows would desync open/VWAP variants from the h=7 horizon,
so gap days are counted and logged as a data-quality note.

Output: printed table + docs/presentation/data/bounce_targets.json.
"""
from __future__ import annotations

import glob
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.ic_diagnostics import forward_returns, nw_tstat  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("exec_bounce")

START, END = "2019-11-01", "2026-06-26"   # identical to dump_stats.py
HORIZON = 7                                # deck stat horizon (7d) and NW lag count
LAKE = ROOT / "data" / "lake" / "spot_klines_5m"
WINDOW_HOURS = 2.0                         # identical to exec_vwap_fill.py
MIN_BARS = 3                               # identical to exec_vwap_fill.py
MAJORS = ["BTC", "ETH", "SOL"]
OUT = ROOT / "docs" / "presentation" / "data"

# Canonical $1MM headline config (mirrors dump_stats.COMBINED_E2_BV26 exactly).
COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_model": "empirical", "cost_nav": 1_000_000, "participation_cap": 0.10,
}

# Guardrail references. STORED = the committed data file the deck figures were generated
# from (stats_suite.json @ HEAD). DECK = the (stale) text on the slide itself.
STORED_Q5Q1_MEAN, STORED_Q5Q1_T, STORED_N = 0.01297602789786502, 2.9622421647429378, 2395
DECK_Q5Q1_MEAN, DECK_Q5Q1_T = 0.0118, 2.85
TOL_MEAN, TOL_T = 0.002, 0.40  # abort thresholds vs the stored JSON (strict reference)


# --------------------------------------------------------------------------------------
# Quintile machinery — verbatim replication of dump_stats.py:199-231, parameterized by
# the target-return panel and the asset subset. ONLY the target definition varies.
# --------------------------------------------------------------------------------------
def quintile_stats(nf: pd.DataFrame, target: pd.DataFrame,
                   symbols: list[str], min_assets: int = 10) -> dict:
    """Per-date forecast quintiles vs a forward-return target; Q5-Q1 spread + NW t."""
    cols = [s for s in symbols if s in nf.columns and s in target.columns]
    common = nf.index.intersection(target.index)
    qrets: dict[int, list] = {q: [] for q in range(1, 6)}
    spread_series: dict = {}
    for dt in common:
        df = pd.DataFrame({"s": nf.loc[dt, cols], "f": target.loc[dt, cols]}).dropna()
        df = df[df["s"].abs() > 1e-12]
        if len(df) < min_assets:
            continue
        try:
            df["q"] = pd.qcut(df["s"].rank(method="first"), 5, labels=False) + 1
        except ValueError:
            continue
        m = df.groupby("q")["f"].mean()
        for q in range(1, 6):
            if q in m.index:
                qrets[q].append(m[q])
        if 1 in m.index and 5 in m.index:
            spread_series[dt] = m[5] - m[1]
    spread = pd.Series(spread_series).sort_index()
    medians = {q: float(np.median(v)) for q, v in qrets.items() if v}
    means = {q: float(np.mean(v)) for q, v in qrets.items() if v}
    med_vals = [medians.get(q, np.nan) for q in range(1, 6)]
    mean_vals = [means.get(q, np.nan) for q in range(1, 6)]
    return {
        "q5_minus_q1_mean": float(spread.mean()) if len(spread) else float("nan"),
        "q5_minus_q1_t_nw": nw_tstat(spread.values, lags=HORIZON) if len(spread) else float("nan"),
        "n_days": int(len(spread)),
        "mean_by_quintile": {f"Q{q}": v for q, v in means.items()},
        "median_by_quintile": {f"Q{q}": v for q, v in medians.items()},
        "monotone_medians": bool(all(np.diff(med_vals) > 0)) if len(medians) == 5 else False,
        "monotone_means": bool(all(np.diff(mean_vals) > 0)) if len(means) == 5 else False,
    }


def top_minus_bottom(nf: pd.DataFrame, target: pd.DataFrame, symbols: list[str]) -> dict:
    """Coarse rank stat for tiny subsets (majors): per-date best-forecast minus
    worst-forecast asset's target return. Requires ALL listed symbols valid that date.
    NOT a Q5-Q1 — reported separately and labeled as T-B."""
    cols = [s for s in symbols if s in nf.columns and s in target.columns]
    common = nf.index.intersection(target.index)
    spread_series: dict = {}
    for dt in common:
        df = pd.DataFrame({"s": nf.loc[dt, cols], "f": target.loc[dt, cols]}).dropna()
        df = df[df["s"].abs() > 1e-12]
        if len(df) < len(cols):        # demand the full subset for comparability
            continue
        spread_series[dt] = float(df.loc[df["s"].idxmax(), "f"] - df.loc[df["s"].idxmin(), "f"])
    spread = pd.Series(spread_series).sort_index()
    return {
        "tb_mean": float(spread.mean()) if len(spread) else float("nan"),
        "tb_t_nw": nw_tstat(spread.values, lags=HORIZON) if len(spread) else float("nan"),
        "n_days": int(len(spread)),
    }


# --------------------------------------------------------------------------------------
# Target constructions
# --------------------------------------------------------------------------------------
def open_to_open_target(fs: FeatureStore, panel_index: pd.DatetimeIndex,
                        symbols: list[str]) -> pd.DataFrame:
    """open_{t+1} -> open_{t+8}, positional shifts on the shared panel index.
    Causality: for a daily bar labeled t spanning [t, t+1) UTC, close_t prints at
    ~t+1 00:00; open_{t+1} is the first tradable print AFTER the decision close."""
    opens = pd.DataFrame({s: fs.ohlcv(s)["open"] for s in symbols})
    opens.index = pd.DatetimeIndex(pd.to_datetime(opens.index))
    n_null = int(opens.isna().sum().sum())
    opens = opens.reindex(panel_index)
    entry = opens.shift(-1)                      # open_{t+1}
    exit_ = opens.shift(-(1 + HORIZON))          # open_{t+8}
    tgt = exit_ / entry - 1.0
    log.info("open-panel: %d raw NaN opens pre-reindex; %d/%d panel cells valid",
             n_null, int(tgt.notna().sum().sum()), tgt.size)
    return tgt


_MORNING_VWAP_CACHE: dict[str, pd.Series] = {}


def _morning_vwap_series(symbol: str) -> pd.Series:
    """Per calendar day D: VWAP of the [D 00:00, D 00:00+WINDOW_HOURS) UTC 5m window
    (quote-volume weighted closes, >=MIN_BARS bars, positive quote volume) —
    the same window/weighting as exec_vwap_fill._window_fill."""
    if symbol in _MORNING_VWAP_CACHE:
        return _MORNING_VWAP_CACHE[symbol]
    files = sorted(glob.glob(str(LAKE / f"symbol={symbol}" / "year=*" / "*.parquet")))
    if not files:
        _MORNING_VWAP_CACHE[symbol] = pd.Series(dtype=float)
        return _MORNING_VWAP_CACHE[symbol]
    frames = []
    for f in files:
        df = pd.read_parquet(f, columns=["open_time", "close", "quote_volume"])
        df = df[df["open_time"].dt.hour < WINDOW_HOURS]  # 00:00 <= t < 02:00 UTC
        frames.append(df)
    bars = pd.concat(frames, ignore_index=True)
    bars = bars[np.isfinite(bars["close"]) & (bars["quote_volume"] > 0)]
    bars["day"] = bars["open_time"].dt.normalize()
    g = bars.groupby("day")
    pv = g.apply(lambda x: float((x["close"] * x["quote_volume"]).sum()
                                 / x["quote_volume"].sum()), include_groups=False)
    cnt = g.size()
    vwap = pv[cnt >= MIN_BARS].sort_index()
    _MORNING_VWAP_CACHE[symbol] = vwap
    return vwap


def vwap_to_vwap_target(panel_index: pd.DatetimeIndex,
                        symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """V_t -> V_{t+7} where V_t = VWAP of the 2h window immediately after close_t
    (i.e. the morning window of calendar day t+1). Returns (target, per-symbol
    valid-mask frame for coverage reporting)."""
    v_after_close = {}
    for s in symbols:
        mv = _morning_vwap_series(s)
        if mv.empty:
            log.warning("5m lake: NO data for %s — symbol degrades to NaN (reported)", s)
            v_after_close[s] = pd.Series(dtype=float)
            continue
        v = mv.copy()
        v.index = v.index - pd.Timedelta(days=1)   # morning of D+1 belongs to close-day D
        v_after_close[s] = v
    V = pd.DataFrame(v_after_close).reindex(panel_index)
    tgt = V.shift(-HORIZON) / V - 1.0
    return tgt, V.notna()


def fmt_row(label: str, st: dict) -> str:
    return (f"{label:34s}  {st['q5_minus_q1_mean']*100:+7.2f}%/7d  "
            f"t_NW={st['q5_minus_q1_t_nw']:+5.2f}  "
            f"mono(med)={'Y' if st['monotone_medians'] else 'N'}  "
            f"mono(mean)={'Y' if st['monotone_means'] else 'N'}  n={st['n_days']}")


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    alts = [s for s in DEFAULT_SYMBOLS if s not in MAJORS]
    log.info("Universe (%d): %s\nMajors: %s | Alts (%d)", len(DEFAULT_SYMBOLS),
             DEFAULT_SYMBOLS, MAJORS, len(alts))

    log.info("Computing book scores...")
    book_scores = _compute_books_parallel(fs)
    log.info("Running canonical $1MM pipeline (daily mode)...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)
    nf = res.net_forecast.copy()
    nf.index = pd.to_datetime(nf.index)

    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    returns_panel.index = pd.to_datetime(returns_panel.index)
    panel_index = returns_panel.index

    # Data-quality note: positional shift-(-7) assumes ~contiguous daily rows.
    gaps = pd.Series(panel_index).diff().dt.days.dropna()
    n_gap = int((gaps > 1).sum())
    log.info("panel index: %d rows, %d gaps >1 day (max gap %d d)",
             len(panel_index), n_gap, int(gaps.max()))

    # ---- targets --------------------------------------------------------------------
    tgt_base = np.expm1(forward_returns(returns_panel, HORIZON))       # close_t -> close_{t+7}
    tgt_open = open_to_open_target(fs, panel_index, DEFAULT_SYMBOLS)   # open_{t+1} -> open_{t+8}
    log.info("Building 2h morning VWAPs from 5m lake (18 symbols)...")
    tgt_vwap, vmask = vwap_to_vwap_target(panel_index, DEFAULT_SYMBOLS)

    # VWAP coverage over the quintile-eligible window (dates where nf has any signal)
    nf_dates = nf.index.intersection(panel_index)
    cov = vmask.reindex(nf_dates).mean().sort_values()
    log.info("\n=== 5m VWAP coverage (fraction of forecast dates with a valid 2h window) ===")
    for s, c in cov.items():
        log.info("  %-5s %6.1f%%", s, 100 * c)

    # ---- baseline + GUARDRAIL ---------------------------------------------------------
    base_all = quintile_stats(nf, tgt_base, DEFAULT_SYMBOLS)
    log.info("\n=== BASELINE REPRODUCTION CHECK (close->close, all 18) ===")
    log.info("reproduced : Q5-Q1 %+7.4f%%  t_NW %+5.2f  n=%d",
             base_all["q5_minus_q1_mean"] * 100, base_all["q5_minus_q1_t_nw"], base_all["n_days"])
    log.info("stored JSON: Q5-Q1 %+7.4f%%  t_NW %+5.2f  n=%d   (stats_suite.json @ HEAD)",
             STORED_Q5Q1_MEAN * 100, STORED_Q5Q1_T, STORED_N)
    log.info("deck text  : Q5-Q1 %+7.4f%%  t_NW %+5.2f          (stale vs its own JSON)",
             DECK_Q5Q1_MEAN * 100, DECK_Q5Q1_T)
    d_mean = abs(base_all["q5_minus_q1_mean"] - STORED_Q5Q1_MEAN)
    d_t = abs(base_all["q5_minus_q1_t_nw"] - STORED_Q5Q1_T)
    if d_mean > TOL_MEAN or d_t > TOL_T:
        log.error("ABORT: baseline failed to reproduce the stored stats_suite numbers "
                  "(d_mean=%.4f%%, d_t=%.2f). Variants would not be comparable.",
                  d_mean * 100, d_t)
        store.close()
        sys.exit(1)
    log.info("guardrail PASS (d_mean=%.4f%%-pts, d_t=%.2f vs stored JSON)", d_mean * 100, d_t)

    # ---- full grid --------------------------------------------------------------------
    # Matched-coverage control: the VWAP variant lives on a smaller (date, asset) set
    # (lake coverage). To attribute any Q5-Q1 change to the PRICE DEFINITION rather than
    # sample composition, also run the baseline target masked to the VWAP-valid cells.
    tgt_base_matched = tgt_base.where(tgt_vwap.notna())
    targets = {"baseline close->close": tgt_base,
               "next-open->next-open": tgt_open,
               "close->close @VWAP coverage": tgt_base_matched,
               "2h VWAP->VWAP (5m lake)": tgt_vwap}
    results: dict = {"_provenance": (
        "exec_bounce_targets.py; methodology = dump_stats.py monotonicity block verbatim, "
        f"only the target return definition varies; window {START}..{END}; NW lags={HORIZON}; "
        "majors reported as top-minus-bottom (3 assets cannot form quintiles)")}
    log.info("\n=== Q5-Q1 UNDER ALTERNATIVE TARGET DEFINITIONS ===")
    for label, tgt in targets.items():
        results[label] = {}
        st_all = quintile_stats(nf, tgt, DEFAULT_SYMBOLS)
        st_alt = quintile_stats(nf, tgt, alts)
        st_maj = top_minus_bottom(nf, tgt, MAJORS)
        results[label]["all_18_quintiles"] = st_all
        results[label]["alts_15_quintiles"] = st_alt
        results[label]["majors_3_top_minus_bottom"] = st_maj
        log.info(fmt_row(f"{label} [all 18]", st_all))
        log.info(fmt_row(f"{label} [alts 15]", st_alt))
        log.info("%s [majors T-B]   %+7.2f%%/7d  t_NW=%+5.2f  n=%d",
                 f"{label:22s}", st_maj["tb_mean"] * 100, st_maj["tb_t_nw"], st_maj["n_days"])

    results["vwap_coverage_by_symbol"] = {s: float(c) for s, c in cov.items()}
    results["panel_gaps_gt_1d"] = n_gap
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bounce_targets.json").write_text(json.dumps(results, indent=2, default=str))
    log.info("\nwrote %s", OUT / "bounce_targets.json")
    store.close()


if __name__ == "__main__":
    main()
