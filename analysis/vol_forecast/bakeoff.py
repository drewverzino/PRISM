"""Stage-0 volatility-forecast bake-off (FORECASTS ONLY — no pipeline wiring).

Question: do causal HAR-RV (Corsi 2009) or GARCH(1,1) (Bollerslev 1986) forecast
realized volatility *better than the incumbent trailing Parkinson-21d estimator*,
with real statistical power? If they don't beat Parkinson as forecasts, Stage 1
(wiring into the strategy) does not happen — that is a valid, reportable result.

Design / causality
-------------------
- Truth proxy = the precomputed 5-minute realized-vol series ``rv_5m`` (Andersen-
  Bollerslev RV, 21-day rolling, annualized on the 365 clock — see
  ``src/data/lake/refine.py``). Rows with ``n_bars < 200`` are dropped.
- Every forecaster and the truth are on the SAME 365 annualization. (Production
  ``parkinson_vol`` annualizes on 252; that 252->365 reconciliation is a Stage-1
  wiring TODO and is applied here only so Parkinson is comparable: we re-scale the
  incumbent by ``sqrt(365/252)``.)
- Truth(t, h=1) = rv_5m[t+1]; Truth(t, h=7) = mean(rv_5m[t+1 .. t+7]). These are
  strictly forward and are used ONLY for scoring, never as inputs.
- The forecast at date t uses only data <= t (enforced + unit-tested in
  ``src/portfolio/vol_forecast.py``). Because ``rv_5m[t]`` is same-day realized,
  when it is fed to a forecaster as a regressor it is lagged inside the forecaster
  (HAR uses ``.shift(1)``; the Parkinson naive forecast uses the value AT t, which
  is itself a trailing 21d estimate -> already causal as a level forecast for t+1).

Scoring
-------
On the common OOS sample shared by all three models (so the comparison is paired):
- QLIKE   = log(sigma_hat^2) + RV/sigma_hat^2   (lower is better; robust to the
            usual proxy-noise bias — Patton 2011).
- MZ-R^2  = R^2 of the Mincer-Zarnowitz regression  RV = a + b*sigma_hat + e
            (and the slope b; an unbiased forecast has a~0, b~1, high R^2).
- RMSE    = sqrt(mean((sigma_hat - RV)^2)).
- Diebold-Mariano test of each model's QLIKE loss vs the Parkinson benchmark
  (HAC/Newey-West variance) -> is any improvement statistically significant?

Outputs: ``docs/presentation/2026-06-27-vol-forecast-bakeoff.md`` (+ ``.json``).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.config import DB_PATH  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.vol_forecast import (  # noqa: E402
    ANNUALIZATION_DAYS,
    garch_forecast,
    har_rv_forecast,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bakeoff")

SQRT_ANN = float(np.sqrt(ANNUALIZATION_DAYS))
SQRT_252 = float(np.sqrt(252.0))
PARKINSON_252_TO_365 = float(np.sqrt(365.0 / 252.0))  # rescale incumbent to 365 clock

N_BARS_MIN = 200
MIN_TRAIN_HAR = 504       # ~2y of daily rows before first HAR forecast
GARCH_REFIT_WINDOW = 504
REFIT_EVERY = 21          # monthly refit cadence for both models

REPRESENTATIVE = ["BTC", "ETH", "SOL", "LINK", "DOGE"]
FULL_18 = [
    "BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
    "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ",
]

START, END = "2017-01-01", "2026-06-27"


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def load_rv_5m(store: DataStore, symbol: str) -> pd.Series:
    """Truth-proxy series: 21d rolling annualized (365) realized vol from 5m bars.

    Returns a daily Series indexed by Timestamp, with rows ``n_bars < 200`` dropped.
    """
    df = store.query("realized_vol", symbol=symbol, columns=["rv_5m", "n_bars"])
    if df.empty:
        return pd.Series(dtype=float, name="rv_5m")
    df = df[df["n_bars"].astype(int) >= N_BARS_MIN]
    s = df["rv_5m"].astype(float)
    s.index = pd.to_datetime(df.index)
    return s.sort_index().rename("rv_5m")


def build_forecasts(
    store: DataStore, fs: FeatureStore, symbol: str, horizon: int
) -> pd.DataFrame:
    """Assemble truth + three OOS forecasts for ``symbol`` at ``horizon``.

    Columns: rv_truth, f_har, f_garch, f_parkinson. All annualized on 365.
    """
    rv_ann = load_rv_5m(store, symbol)  # annualized 21d RV (365)
    if rv_ann.empty or len(rv_ann) < MIN_TRAIN_HAR + 50:
        return pd.DataFrame()

    # --- Truth: forward-realized rv_5m over [t+1, t+h] (scoring only) -----------
    if horizon == 1:
        rv_truth = rv_ann.shift(-1)
    else:
        # mean of next h values, aligned to t (forward-looking; scoring only)
        rv_truth = rv_ann.shift(-1).rolling(horizon, min_periods=horizon).mean()
    rv_truth = rv_truth.rename("rv_truth")

    # --- HAR-RV: deannualize the 21d RV to a daily-vol scale for the regression,
    #     then re-annualize inside the forecaster (×sqrt(365)). Self-consistent. ---
    rv_daily_scale = rv_ann / SQRT_ANN  # decimal daily-vol level
    f_har = har_rv_forecast(
        rv_daily_scale,
        horizon=horizon,
        min_train=MIN_TRAIN_HAR,
        window=None,            # expanding
        refit_every=REFIT_EVERY,
    ).rename("f_har")

    # --- GARCH(1,1) on daily log returns (decimal) -----------------------------
    # NOTE: FeatureStore accessors return a STRING date index; rv_5m here is
    # datetime. Normalize every series to a DatetimeIndex before concat, else the
    # join silently produces all-NaN (a date-alignment lookahead-class bug).
    rets = fs.log_returns(symbol, horizon=1).dropna()
    rets.index = pd.to_datetime(rets.index)
    f_garch = garch_forecast(
        rets,
        horizon=horizon,
        refit_window=GARCH_REFIT_WINDOW,
        refit_every=REFIT_EVERY,
    ).rename("f_garch")

    # --- Parkinson-21d incumbent: trailing estimate AT t is the naive (random-walk
    #     in vol) forecast for the forward window. Rescaled 252->365 to match clock. -
    park_252 = fs.parkinson_vol(symbol, window=21)
    park_252.index = pd.to_datetime(park_252.index)
    f_park = (park_252 * PARKINSON_252_TO_365).rename("f_parkinson")

    frame = pd.concat([rv_truth, f_har, f_garch, f_park], axis=1, sort=True)
    # Common OOS sample: every column present (paired comparison).
    frame = frame.dropna()
    # Guard: strictly positive forecasts (QLIKE needs log sigma^2).
    for c in ["f_har", "f_garch", "f_parkinson"]:
        frame = frame[frame[c] > 0]
    frame = frame[frame["rv_truth"] > 0]
    return frame


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def qlike(rv: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE loss: log(sigma^2) + rv^2/sigma^2.

    Uses the *variance* proxy rv^2 against the *variance* forecast sigma^2, the
    standard volatility-proxy-robust form (Patton 2011). Lower is better.
    """
    s2 = sigma**2
    return np.log(s2) + (rv**2) / s2


def mincer_zarnowitz(rv: np.ndarray, sigma: np.ndarray) -> tuple[float, float, float]:
    """OLS  rv = a + b*sigma + e.  Returns (intercept a, slope b, R^2)."""
    X = np.column_stack([np.ones_like(sigma), sigma])
    beta, *_ = np.linalg.lstsq(X, rv, rcond=None)
    pred = X @ beta
    ss_res = float(np.sum((rv - pred) ** 2))
    ss_tot = float(np.sum((rv - rv.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(beta[0]), float(beta[1]), r2


def rmse(rv: np.ndarray, sigma: np.ndarray) -> float:
    return float(np.sqrt(np.mean((sigma - rv) ** 2)))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> tuple[float, float]:
    """DM test on loss differential d = loss_a - loss_b with HAC (Newey-West) SE.

    Returns (DM statistic, two-sided p-value). Negative stat => model A (loss_a)
    has *lower* loss than B (better). Lag truncation = h-1 (standard for h-step).
    """
    from scipy import stats

    d = loss_a - loss_b
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return float("nan"), float("nan")
    dbar = d.mean()
    lag = max(h - 1, 0)
    gamma0 = np.sum((d - dbar) ** 2) / n
    var = gamma0
    for k in range(1, lag + 1):
        cov = np.sum((d[k:] - dbar) * (d[:-k] - dbar)) / n
        w = 1.0 - k / (lag + 1)  # Bartlett kernel
        var += 2.0 * w * cov
    if var <= 0:
        return float("nan"), float("nan")
    dm = dbar / np.sqrt(var / n)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(dm)))
    return float(dm), float(p)


def score_symbol(frame: pd.DataFrame, horizon: int) -> dict:
    rv = frame["rv_truth"].values
    models = {"har": "f_har", "garch": "f_garch", "parkinson": "f_parkinson"}
    out: dict = {"n_obs": int(len(frame)),
                 "start": str(frame.index.min().date()),
                 "end": str(frame.index.max().date())}
    losses = {}
    for name, col in models.items():
        sig = frame[col].values
        a, b, r2 = mincer_zarnowitz(rv, sig)
        ql = qlike(rv, sig)
        losses[name] = ql
        out[name] = {
            "qlike": float(np.mean(ql)),
            "mz_intercept": a,
            "mz_slope": b,
            "mz_r2": r2,
            "rmse": rmse(rv, sig),
        }
    # DM tests vs Parkinson benchmark (model - parkinson; negative => model better)
    for name in ["har", "garch"]:
        dm, p = diebold_mariano(losses[name], losses["parkinson"], horizon)
        out[name]["dm_vs_parkinson_stat"] = dm
        out[name]["dm_vs_parkinson_p"] = p
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(symbols: list[str], horizons=(1, 7)) -> dict:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=symbols, start=START, end=END)
    results: dict = {"config": {
        "n_bars_min": N_BARS_MIN, "min_train_har": MIN_TRAIN_HAR,
        "garch_refit_window": GARCH_REFIT_WINDOW, "refit_every": REFIT_EVERY,
        "annualization_days": ANNUALIZATION_DAYS,
        "parkinson_252_to_365_rescale": PARKINSON_252_TO_365,
        "start": START, "end": END, "symbols": symbols,
    }, "per_asset": {}, "pooled": {}}
    try:
        # collect per-asset frames so we can also pool the common OOS samples
        frames_by_h: dict[int, dict[str, pd.DataFrame]] = {h: {} for h in horizons}
        for sym in symbols:
            for h in horizons:
                frame = build_forecasts(store, fs, sym, h)
                if frame.empty or len(frame) < 100:
                    log.warning("%s h=%d: insufficient OOS sample (%d) — skipped",
                                sym, h, 0 if frame.empty else len(frame))
                    continue
                frames_by_h[h][sym] = frame
                results["per_asset"].setdefault(sym, {})[f"h{h}"] = score_symbol(frame, h)
                log.warning("%s h=%d scored: n=%d", sym, h, len(frame))
    finally:
        store.close()

    # Pooled: stack all per-asset common-OOS frames, score once.
    for h in horizons:
        if not frames_by_h[h]:
            continue
        pooled = pd.concat(frames_by_h[h].values(), axis=0, ignore_index=True)
        pooled.index = pd.RangeIndex(len(pooled))  # DM lag uses position; fine pooled
        # score_symbol needs a date index for start/end; fake one
        pooled_dated = pooled.copy()
        pooled_dated.index = pd.date_range("2000-01-01", periods=len(pooled_dated))
        results["pooled"][f"h{h}"] = score_symbol(pooled_dated, h)
        results["pooled"][f"h{h}"]["n_assets"] = len(frames_by_h[h])
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(x: float, nd: int = 4) -> str:
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_report(results: dict, out_md: Path, out_json: Path) -> None:
    out_json.write_text(json.dumps(results, indent=2))

    lines: list[str] = []
    lines.append("# Stage-0 Volatility-Forecast Bake-Off")
    lines.append("")
    lines.append(f"_Generated {date.today().isoformat()}. FORECASTS ONLY — no pipeline wiring._")
    lines.append("")
    lines.append("**Question.** Do causal HAR-RV (Corsi 2009) or GARCH(1,1) "
                 "(Bollerslev 1986) forecast realized vol better than the incumbent "
                 "trailing Parkinson-21d estimator, with statistical power? If not, "
                 "Stage 1 (wiring) does not happen.")
    lines.append("")
    cfg = results["config"]
    lines.append("**Setup.** Truth = 5-minute `rv_5m` (21d rolling, 365-annualized; "
                 f"`n_bars >= {cfg['n_bars_min']}`). h=1 truth = next-day `rv_5m`; "
                 "h=7 truth = mean of next 7. All three forecasts on the SAME 365 "
                 f"clock (Parkinson rescaled 252->365 by ×{_fmt(cfg['parkinson_252_to_365_rescale'])}). "
                 f"HAR min-train {cfg['min_train_har']} rows; GARCH refit window "
                 f"{cfg['garch_refit_window']}, both refit every {cfg['refit_every']} days. "
                 "Common (paired) OOS sample per asset.")
    lines.append("")
    lines.append("**Scoring.** QLIKE = log σ̂² + RV²/σ̂² (lower better, Patton 2011); "
                 "Mincer-Zarnowitz R² and slope (unbiased: slope≈1); RMSE. "
                 "Diebold-Mariano: each model's QLIKE vs the Parkinson benchmark "
                 "(Newey-West HAC, lag h-1). DM stat < 0 ⇒ model beats Parkinson; "
                 "p < 0.05 ⇒ significant.")
    lines.append("")

    for h in (1, 7):
        hk = f"h{h}"
        lines.append(f"## Horizon h={h}")
        lines.append("")
        # Pooled table
        pooled = results["pooled"].get(hk)
        if pooled:
            lines.append(f"### Pooled (n_obs={pooled['n_obs']}, "
                         f"n_assets={pooled.get('n_assets','?')})")
            lines.append("")
            lines.append("| Model | QLIKE | MZ-R² | MZ-slope | MZ-intercept | RMSE | DM vs Park (stat, p) |")
            lines.append("|---|---|---|---|---|---|---|")
            for name, label in [("parkinson", "Parkinson-21d"), ("har", "HAR-RV"), ("garch", "GARCH(1,1)")]:
                m = pooled[name]
                dm = (f"{_fmt(m.get('dm_vs_parkinson_stat'),3)}, "
                      f"{_fmt(m.get('dm_vs_parkinson_p'),4)}") if name != "parkinson" else "— (ref)"
                lines.append(f"| {label} | {_fmt(m['qlike'])} | {_fmt(m['mz_r2'])} | "
                             f"{_fmt(m['mz_slope'])} | {_fmt(m['mz_intercept'])} | "
                             f"{_fmt(m['rmse'])} | {dm} |")
            lines.append("")

        # Per-asset QLIKE + MZ-R² summary
        lines.append("### Per-asset")
        lines.append("")
        lines.append("| Asset | n | QLIKE Park | QLIKE HAR | QLIKE GARCH | "
                     "R² Park | R² HAR | R² GARCH | DM HAR p | DM GARCH p |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for sym, byh in results["per_asset"].items():
            if hk not in byh:
                continue
            r = byh[hk]
            lines.append(
                f"| {sym} | {r['n_obs']} | "
                f"{_fmt(r['parkinson']['qlike'])} | {_fmt(r['har']['qlike'])} | {_fmt(r['garch']['qlike'])} | "
                f"{_fmt(r['parkinson']['mz_r2'])} | {_fmt(r['har']['mz_r2'])} | {_fmt(r['garch']['mz_r2'])} | "
                f"{_fmt(r['har'].get('dm_vs_parkinson_p'),4)} | {_fmt(r['garch'].get('dm_vs_parkinson_p'),4)} |"
            )
        lines.append("")

    out_md.write_text("\n".join(lines))
    log.warning("wrote %s and %s", out_md, out_json)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    full = "--full" in sys.argv
    symbols = FULL_18 if full else REPRESENTATIVE
    res = run(symbols, horizons=(1, 7))
    out_md = REPO / "docs" / "presentation" / "2026-06-27-vol-forecast-bakeoff.md"
    out_json = REPO / "docs" / "presentation" / "2026-06-27-vol-forecast-bakeoff.json"
    write_report(res, out_md, out_json)

    # Console summary
    for h in (1, 7):
        hk = f"h{h}"
        p = res["pooled"].get(hk)
        if not p:
            continue
        print(f"\n=== POOLED h={h} (n={p['n_obs']}, assets={p.get('n_assets')}) ===")
        for name in ["parkinson", "har", "garch"]:
            m = p[name]
            extra = ""
            if name != "parkinson":
                extra = (f"  DM_vs_park stat={_fmt(m.get('dm_vs_parkinson_stat'),3)} "
                         f"p={_fmt(m.get('dm_vs_parkinson_p'),4)}")
            print(f"  {name:10s} QLIKE={_fmt(m['qlike'])}  "
                  f"MZ-R2={_fmt(m['mz_r2'])}  slope={_fmt(m['mz_slope'])}  "
                  f"RMSE={_fmt(m['rmse'])}{extra}")
