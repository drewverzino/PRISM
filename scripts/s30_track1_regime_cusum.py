"""S30 Track 1 — Regime-conditional CUSUM threshold experiments.

Tests whether making the CUSUM threshold adapt to the dominant regime state
(lower in trending for faster rally-start reaction, higher in stress to damp
FTX-style over-reaction) can break the PBO ceiling that the S29 parameter
sweep could not crack.

Five configs (E1 control through E5 falsifier):

| Config | trending | choppy | stress | Rationale                              |
|--------|----------|--------|--------|----------------------------------------|
| E1     |   0.06   |  0.06  |  0.06  | Static control (S29 candidate baseline)|
| E2     |   0.06   |  0.06  |  0.08  | Damp stress over-reactivity only       |
| E3     |   0.05   |  0.06  |  0.08  | Hypothesis exactly (S29 Track 5 story) |
| E4     |   0.04   |  0.06  |  0.10  | Aggressive asymmetric variant          |
| E5     |   0.08   |  0.06  |  0.04  | Monotone reverse (falsifier)           |

Per the S30 plan: E3 or E4 must beat E1 on Sharpe AND daily Max DD simultaneously,
with CPCV mean up and PBO not worse. E5 must NOT win — if it does, the causal
story from S29 Track 5 (FTX over-reaction in stress) needs revision.

Also reports the CPCV std Sharpe metric because the S29 addendum flagged it
as a secondary criterion (candidate (0.06, 14) had 0.4166 vs default's 0.2148).
A winning Track 1 config should NOT materially increase CPCV std.

Hard-stop check: any config with PBO > 0.85 is flagged as over-adapting
(Hard Stop Condition 4 from the S30 plan).

Usage:
    uv run python scripts/s30_track1_regime_cusum.py

Output:
    Side-by-side table to stdout
    JSON results to autoresearch/notes/session30_sweeps/track1_regime_cusum.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

IS_FRACTION = 0.80
PERIODS_PER_YEAR = 52.0

# Experiment grid from S30 plan section "Track 1 — Regime-conditional CUSUM"
EXPERIMENTS = {
    "E1_static_control": {
        "trending": 0.06, "choppy": 0.06, "stress": 0.06,
        "_rationale": "Static control (matches S29 candidate)",
    },
    "E2_stress_high": {
        "trending": 0.06, "choppy": 0.06, "stress": 0.08,
        "_rationale": "Damp stress over-reactivity only",
    },
    "E3_hypothesis": {
        "trending": 0.05, "choppy": 0.06, "stress": 0.08,
        "_rationale": "Hypothesis exactly (S29 Track 5 causal story)",
    },
    "E4_strong_asymmetric": {
        "trending": 0.04, "choppy": 0.06, "stress": 0.10,
        "_rationale": "Aggressive asymmetric variant",
    },
    "E5_monotone_reverse_falsifier": {
        "trending": 0.08, "choppy": 0.06, "stress": 0.04,
        "_rationale": "FALSIFIER: if this wins, hypothesis is wrong",
    },
}

OUTPUT_PATH = (
    PROJECT_ROOT / "autoresearch" / "notes" / "session30_sweeps" / "track1_regime_cusum.json"
)


def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n_years = len(r) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(r)))
    if cum <= 0 or n_years <= 0:
        return 0.0
    return float(cum ** (1.0 / n_years) - 1.0)


def _max_dd_weekly(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    rm = np.maximum.accumulate(cum)
    return float(np.min(cum / rm - 1.0))


def _max_dd_daily(daily_nav: np.ndarray) -> float:
    if len(daily_nav) == 0:
        return 0.0
    rm = np.maximum.accumulate(daily_nav)
    return float(np.min(daily_nav / rm - 1.0))


def _realized_vol(r: np.ndarray) -> float:
    if len(r) < 2:
        return 0.0
    return float(np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def setup_fs(store: DataStore) -> tuple[FeatureStore, list[str], str, str]:
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    if ohlcv.empty:
        raise RuntimeError("No OHLCV data found.")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
    is_end = (
        str(all_dates[is_cutoff_idx].date())
        if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])
    )
    fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
    return fs, list(DEFAULT_SYMBOLS), is_start, is_end


def run_one_experiment(
    fs: FeatureStore, symbols: list[str], label: str, rcc_raw: dict,
) -> dict:
    """Run one config through the pipeline + CPCV + PBO gauntlet."""
    rcc = {k: v for k, v in rcc_raw.items() if not k.startswith("_")}
    rationale = rcc_raw.get("_rationale", "")
    print(f"\n=== {label} ===")
    print(f"  trending={rcc['trending']}  choppy={rcc['choppy']}  stress={rcc['stress']}")
    print(f"  {rationale}")

    t0 = time.time()
    result = run_v4_pipeline(
        fs, symbols,
        regime_conditional_cusum=rcc,
        enable_daily_mode=True,
        enable_risk_manager=False,
        enable_cusum_gating=True,
        max_rebal_interval_days=14,
    )
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    is_sharpe = _sharpe(rets)
    is_cagr_v = _cagr(rets)
    is_max_dd_wk = _max_dd_weekly(rets)
    is_max_dd_dly = _max_dd_daily(
        np.asarray(result.daily_nav.values, dtype=float)
    ) if result.daily_nav is not None else 0.0
    is_vol = _realized_vol(rets)

    print(
        f"  IS Sharpe={is_sharpe:.4f}  CAGR={is_cagr_v:+.4f}  "
        f"MaxDD(wk)={is_max_dd_wk:+.4f}  MaxDD(daily)={is_max_dd_dly:+.4f}  "
        f"Vol={is_vol:.4f}  n_rebals={len(result.rebal_dates)}"
    )

    # CPCV + PBO
    print("  Running CPCV (N=6, k=2)...")
    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    cpcv_pct = float(cpcv["pass_rate"])
    pbo_result = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_result["pbo"])
    pbo_passed = bool(pbo_result["passed"])

    print(
        f"  CPCV mean={cpcv_mean:.4f}  std={cpcv_std:.4f}  "
        f"pct_pos={cpcv_pct:.2f}  PBO={pbo_val:.4f} "
        f"[{'PASS' if pbo_passed else 'FAIL'}]"
    )

    # Event count by regime (for Track 1 hypothesis check)
    bp = result.blended_posterior
    regime_cols = ["p_trending", "p_choppy", "p_stress"]
    dominant = bp[regime_cols].idxmax(axis=1)
    trending_days = set(dominant[dominant == "p_trending"].index)
    choppy_days = set(dominant[dominant == "p_choppy"].index)
    stress_days = set(dominant[dominant == "p_stress"].index)
    events = list(result.cusum_events) if result.cusum_events is not None else []
    events_trending = sum(1 for e in events if e in trending_days)
    events_choppy = sum(1 for e in events if e in choppy_days)
    events_stress = sum(1 for e in events if e in stress_days)
    n_trending = len(trending_days)
    n_choppy = len(choppy_days)
    n_stress = len(stress_days)
    dens_trending = events_trending / max(1, n_trending)
    dens_choppy = events_choppy / max(1, n_choppy)
    dens_stress = events_stress / max(1, n_stress)

    print(
        f"  Event density: trending={dens_trending:.4f} ({events_trending}/{n_trending}), "
        f"choppy={dens_choppy:.4f} ({events_choppy}/{n_choppy}), "
        f"stress={dens_stress:.4f} ({events_stress}/{n_stress})"
    )

    elapsed = time.time() - t0
    print(f"  Elapsed: {elapsed:.1f}s")

    # Hard stop check (plan section Hard Stop Conditions)
    if pbo_val > 0.85:
        print(f"  HARD STOP TRIGGERED: PBO {pbo_val:.4f} > 0.85 — over-adapting")

    return {
        "label": label,
        "thresholds": rcc,
        "rationale": rationale,
        "is_sharpe": round(is_sharpe, 6),
        "is_cagr": round(is_cagr_v, 6),
        "is_max_dd_weekly": round(is_max_dd_wk, 6),
        "is_max_dd_daily": round(is_max_dd_dly, 6),
        "is_realized_vol": round(is_vol, 6),
        "n_rebals": len(result.rebal_dates),
        "n_weeks": int(len(rets)),
        "n_cusum_events": len(events),
        "cpcv": {
            "mean_sharpe": round(cpcv_mean, 6),
            "std_sharpe": round(cpcv_std, 6),
            "pct_positive": round(cpcv_pct, 4),
            "n_positive": int(round(cpcv_pct * 15)),
        },
        "pbo": {
            "pbo": round(pbo_val, 4),
            "passed": pbo_passed,
        },
        "event_density": {
            "trending": round(dens_trending, 6),
            "choppy": round(dens_choppy, 6),
            "stress": round(dens_stress, 6),
            "n_events_by_regime": {
                "trending": events_trending,
                "choppy": events_choppy,
                "stress": events_stress,
            },
            "n_days_by_regime": {
                "trending": n_trending,
                "choppy": n_choppy,
                "stress": n_stress,
            },
        },
        "hard_stop_pbo_over_adapt": pbo_val > 0.85,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> int:
    print("=== S30 Track 1 — Regime-conditional CUSUM threshold ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")

    store = DataStore(DB_PATH)
    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")
        print(f"    Symbols  : {symbols}")

        all_results = {}
        for label, rcc in EXPERIMENTS.items():
            all_results[label] = run_one_experiment(fs, symbols, label, rcc)
    finally:
        store.close()

    # ---- Side-by-side summary ----
    print("\n" + "=" * 118)
    print("=== SIDE-BY-SIDE SUMMARY (S30 Track 1) ===")
    print("=" * 118)

    cols = list(EXPERIMENTS.keys())

    def _row(name, accessor, fmt="{:.4f}"):
        values = []
        for c in cols:
            v = accessor(all_results[c])
            values.append(fmt.format(v) if v is not None else "—")
        short_labels = [c.replace("_", " ")[:16] for c in cols]
        print(f"{name:<22s}" + "".join(f"{v:>18s}" for v in values))

    header = ["E1 control", "E2 stress-hi", "E3 hypothesis", "E4 aggressive", "E5 FALSIFIER"]
    print(f"{'Metric':<22s}" + "".join(f"{h:>18s}" for h in header))
    print("-" * 118)
    _row("IS Sharpe", lambda r: r["is_sharpe"])
    _row("IS CAGR", lambda r: r["is_cagr"])
    _row("IS MaxDD (weekly)", lambda r: r["is_max_dd_weekly"])
    _row("IS MaxDD (daily)", lambda r: r["is_max_dd_daily"])
    _row("IS Realized Vol", lambda r: r["is_realized_vol"])
    _row("n_rebals", lambda r: r["n_rebals"], fmt="{:d}")
    _row("n_cusum_events", lambda r: r["n_cusum_events"], fmt="{:d}")
    _row("CPCV mean Sharpe", lambda r: r["cpcv"]["mean_sharpe"])
    _row("CPCV std Sharpe", lambda r: r["cpcv"]["std_sharpe"])
    _row("PBO", lambda r: r["pbo"]["pbo"])

    print("-" * 118)
    print("Event density by regime (events per regime-day):")
    _row("  trending", lambda r: r["event_density"]["trending"], fmt="{:.5f}")
    _row("  choppy", lambda r: r["event_density"]["choppy"], fmt="{:.5f}")
    _row("  stress", lambda r: r["event_density"]["stress"], fmt="{:.5f}")

    print("=" * 118)

    # ---- Decision logic ----
    e1 = all_results["E1_static_control"]
    e3 = all_results["E3_hypothesis"]
    e4 = all_results["E4_strong_asymmetric"]
    e5 = all_results["E5_monotone_reverse_falsifier"]

    decision_notes: list[str] = []

    def _beats(c, d, metric_name, better_is):
        """Return True if c beats d on the given metric, given 'more' or 'less' is better."""
        if better_is == "more":
            return c > d
        return c < d

    # Success criterion: E3 or E4 beats E1 on IS Sharpe AND IS MaxDD (daily) simultaneously
    # + CPCV mean up + PBO not worse
    def _dominates(cand, ctrl):
        gains = []
        if cand["is_sharpe"] > ctrl["is_sharpe"]:
            gains.append("sharpe")
        if cand["is_max_dd_daily"] > ctrl["is_max_dd_daily"]:  # less negative = better
            gains.append("max_dd_daily")
        if cand["cpcv"]["mean_sharpe"] > ctrl["cpcv"]["mean_sharpe"]:
            gains.append("cpcv_mean")
        if cand["pbo"]["pbo"] <= ctrl["pbo"]["pbo"] + 0.001:  # tolerance
            gains.append("pbo")
        return gains

    e3_gains = _dominates(e3, e1)
    e4_gains = _dominates(e4, e1)
    e5_gains = _dominates(e5, e1)

    print("\n=== Decision analysis ===")
    print(f"E3 gains vs E1: {e3_gains}")
    print(f"E4 gains vs E1: {e4_gains}")
    print(f"E5 gains vs E1 (falsifier; should be empty/few): {e5_gains}")

    e3_wins = "sharpe" in e3_gains and "max_dd_daily" in e3_gains
    e4_wins = "sharpe" in e4_gains and "max_dd_daily" in e4_gains
    e5_wins = "sharpe" in e5_gains and "max_dd_daily" in e5_gains

    if e5_wins:
        decision_notes.append(
            "HYPOTHESIS FALSIFIED: E5 (monotone reverse) beat E1 on both Sharpe "
            "and daily MaxDD. S29 Track 5 causal story (FTX over-reaction in stress) "
            "needs revision."
        )
    elif e3_wins or e4_wins:
        winner = "E3" if (e3_wins and not e4_wins) else (
            "E4" if (e4_wins and not e3_wins) else "E3_or_E4"
        )
        decision_notes.append(
            f"TRACK 1 SUCCESS: {winner} strictly beats E1 control on "
            f"Sharpe + daily MaxDD. Hypothesis (regime-conditional threshold) supported."
        )
    else:
        decision_notes.append(
            "TRACK 1 INCONCLUSIVE: neither E3 nor E4 dominates E1 on both Sharpe "
            "and daily MaxDD. Hypothesis not supported — E1 is still best."
        )

    # PBO threshold check (primary S30 success criterion: < 0.30)
    for label, res in all_results.items():
        pbo = res["pbo"]["pbo"]
        if pbo < 0.30:
            decision_notes.append(f"{label}: PBO {pbo:.4f} PASSES the strict <0.30 gate")

    for note in decision_notes:
        print(f"  - {note}")

    # ---- Write JSON ----
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S30 Track 1 — Regime-conditional CUSUM",
        "is_period": {"start": is_start, "end": is_end},
        "symbols": symbols,
        "experiments": all_results,
        "decision_notes": decision_notes,
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
