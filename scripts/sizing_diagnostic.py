"""Position sizing diagnostic — trace signal magnitude through the full chain.

Runs the complete pipeline on real data and prints the value at each stage
to identify where multiplicative attenuation is throttling positions.

Usage:
    uv run python scripts/sizing_diagnostic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.regime.rule_based import RuleBasedClassifier
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.blender import RegimeBlender
from src.portfolio.combiner import compute_net_forecast, normalize_book_signals
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
from src.portfolio.cusum import symmetric_cusum_filter


def main():
    store = DataStore(str(DB_PATH))
    symbols = DEFAULT_SYMBOLS
    fs = FeatureStore(store, symbols, "2022-01-01", "2026-01-01")

    # --- Stage 1: Raw book signals ---
    raw_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    print("=" * 70)
    print("PRISM POSITION SIZING DIAGNOSTIC")
    print("=" * 70)

    print("\n--- Stage 1: Raw Book Signals ---")
    for book, df in raw_scores.items():
        vals = df.stack().dropna()
        nonzero = (vals.abs() > 1e-6).mean()
        print(f"  {book.upper():4s}  mean|signal|={vals.abs().mean():.4f}  "
              f"std={vals.std():.4f}  nonzero={nonzero:.1%}  n={len(vals)}")

    # --- Stage 2: Normalized signals ---
    norm_scores = normalize_book_signals(raw_scores, target_scale=0.25)

    print("\n--- Stage 2: Normalized Signals (target_scale=0.25) ---")
    for book, df in norm_scores.items():
        vals = df.stack().dropna()
        nonzero = (vals.abs() > 1e-6).mean()
        print(f"  {book.upper():4s}  mean|signal|={vals.abs().mean():.4f}  "
              f"std={vals.std():.4f}  nonzero={nonzero:.1%}")

    # --- CUSUM events ---
    btc_returns = fs.log_returns("BTC", 1)
    cusum_events = symmetric_cusum_filter(btc_returns, threshold=0.05)
    print(f"\n--- CUSUM Filter ---")
    print(f"  Events: {len(cusum_events)} over {len(btc_returns)} days "
          f"({len(cusum_events)/len(btc_returns)*365:.0f}/year)")

    # --- Stage 3: Net forecast ---
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

    net_forecast = compute_net_forecast(raw_scores, regime_weights,
                                        normalize=True, target_scale=0.25,
                                        cusum_events=cusum_events)

    print("\n--- Stage 3: Net Forecast (regime-weighted, CUSUM-gated) ---")
    for sym in symbols:
        vals = net_forecast[sym].dropna()
        print(f"  {sym:5s}  mean|f|={vals.abs().mean():.5f}  "
              f"mean(f)={vals.mean():+.5f}  max|f|={vals.abs().max():.4f}")
    all_f = net_forecast.stack().dropna()
    print(f"  ALL    mean|f|={all_f.abs().mean():.5f}")

    # --- Regime distribution ---
    print("\n--- Regime Distribution ---")
    exposure = regime_weights["exposure_scalar"]
    print(f"  mean exposure_scalar: {exposure.mean():.3f}")
    print(f"  median: {exposure.median():.3f}  min: {exposure.min():.3f}  max: {exposure.max():.3f}")

    # --- Stage 4: Conviction ---
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    print("\n--- Stage 4: Conviction (alignment^0.3 x vol_stab^0.2) ---")
    for sym in symbols:
        vals = conviction[sym].dropna()
        print(f"  {sym:5s}  mean={vals.mean():.4f}  min={vals.min():.4f}  max={vals.max():.4f}")

    # --- Stage 5-7: Position weights ---
    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    raw_weights_all = []
    post_exposure_all = []
    post_granularity_all = []

    for dt in rebal_dates:
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in symbols
        })
        exp_scalar = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

        # Raw Carver weight (no exposure scalar)
        raw_w = compute_target_weights(forecasts_t, conviction_t, vol_t,
                                       nav=20000, exposure_scalar=1.0)
        raw_weights_all.append(raw_w)

        # With exposure scalar (current behavior)
        post_exp = compute_target_weights(forecasts_t, conviction_t, vol_t,
                                          nav=20000, exposure_scalar=exp_scalar)
        post_exposure_all.append(post_exp)

        # After granularity filter
        post_gran = apply_granularity_filter(post_exp, 20000)
        post_granularity_all.append(post_gran)

    raw_w_df = pd.DataFrame(raw_weights_all, index=rebal_dates)
    post_exp_df = pd.DataFrame(post_exposure_all, index=rebal_dates)
    post_gran_df = pd.DataFrame(post_granularity_all, index=rebal_dates)

    print("\n--- Stage 5: Carver Raw Weights (no exposure_scalar) ---")
    for sym in symbols:
        vals = raw_w_df[sym].dropna()
        print(f"  {sym:5s}  mean|w|={vals.abs().mean():.5f}  "
              f"notional=${vals.abs().mean()*20000:.0f}")

    print("\n--- Stage 6: Post-Exposure Weights (x exposure_scalar) ---")
    for sym in symbols:
        vals = post_exp_df[sym].dropna()
        print(f"  {sym:5s}  mean|w|={vals.abs().mean():.5f}  "
              f"notional=${vals.abs().mean()*20000:.0f}")

    print("\n--- Stage 7: Post-Granularity Filter ($150 min) ---")
    for sym in symbols:
        vals = post_gran_df[sym]
        nonzero = (vals.abs() > 1e-8).mean()
        print(f"  {sym:5s}  mean|w|={vals.abs().mean():.5f}  "
              f"notional=${vals.abs().mean()*20000:.0f}  "
              f"survival={nonzero:.1%}")

    # --- Stage 8: Portfolio-level stats ---
    gross_exposure = post_gran_df.abs().sum(axis=1)
    print("\n--- Stage 8: Portfolio-Level ---")
    print(f"  mean gross exposure: {gross_exposure.mean():.4f} ({gross_exposure.mean()*100:.2f}% of NAV)")
    print(f"  max gross exposure:  {gross_exposure.max():.4f}")
    print(f"  mean # active positions: {(post_gran_df.abs() > 1e-8).sum(axis=1).mean():.1f} / {len(symbols)}")

    # Approximate realized vol
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    port_rets = []
    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        w = post_gran_df.loc[dt]
        mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        pr = returns_panel.loc[mask]
        if not pr.empty:
            port_rets.append(sum(w.get(s, 0) * pr[s].sum() for s in symbols))
    port_rets = pd.Series(port_rets)
    realized_vol = port_rets.std() * np.sqrt(52)
    print(f"  realized ann. vol: {realized_vol:.2%} (target: 15%)")
    print(f"  vol utilization: {realized_vol/0.15:.1%}")

    print("\n" + "=" * 70)
    print("DIAGNOSIS SUMMARY")
    print("=" * 70)
    mult = all_f.abs().mean()
    conv_mean = conviction.stack().dropna().mean()
    exp_mean = exposure.mean()
    print(f"  Forecast magnitude:     {mult:.5f}")
    print(f"  x Conviction:           {conv_mean:.4f}")
    print(f"  x Exposure scalar:      {exp_mean:.4f}  (APPLIED AGAIN in constructor)")
    print(f"  = effective multiplier: {mult * conv_mean * exp_mean:.5f}")
    print(f"  Double exposure effect: scalar^1.3 = {exp_mean**1.3:.4f} vs intended {exp_mean:.4f}")
    print(f"  Vol utilization:        {realized_vol/0.15:.1%}")

    store.close()


if __name__ == "__main__":
    main()
