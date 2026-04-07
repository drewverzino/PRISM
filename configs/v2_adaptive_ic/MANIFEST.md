# Config v2 — Adaptive IC-Weighted Signal Gating

**Frozen:** 2026-04-06
**Status:** Active config. Addresses TFL IC decay via adaptive component gating.
**Derived from:** v1 + extended backtest findings + decay diagnosis

## Key Changes from v1
1. **Adaptive IC gating on ALL 4 books:** Monthly refit (21d), 63-day lagged
   Spearman IC, components with IC <= 0.02 gated off, weights renormalized.
   Zero new parameters (reuses existing 63d z-score window).
2. **8 new signal components (2 per book):**
   - TFL-6: Fear & Greed trend momentum (28d change, z-scored)
   - TFL-7: DVOL compression during uptrend (BTC/ETH only)
   - TFS-5: Google Trends search decline (inverted 4w SVI momentum)
   - TFS-6: Fear & Greed sentiment deterioration (decline from elevated)
   - CTL-5: Fear & Greed extreme low + recovery (autoresearch exp 28, IC +0.038)
   - CTL-6: DVOL spike + recovery (autoresearch exp 18, IC +0.011)
   - CTS-5: Fear & Greed euphoria topping (high + declining)
   - CTS-6: Google Trends mania peak (SVI at 63d high + declining)
3. **Unequal prior weights:** Original components get 2x weight of new signals.
   Rationale: originals survived 89 autoresearch experiments; new signals have
   zero track record. IC gating adjusts from this prior as evidence accumulates.
4. **IC threshold 0.02:** Filters noise from barely-positive IC signals.
5. **Template weights UNCHANGED from v1** (locked per Rule 6).

## Validation Results (Extended 2019-11 to 2026-04, 321 weeks)
- Sharpe: 1.239 | CAGR: 27.6% | MaxDD: -22.6%
- PBO: 0.125 (BEST EVER — 87.5% OOS confidence)
- CPCV: 15/15 positive (100%), mean SR 1.328, min path 0.18
- Bootstrap 95% CI: [0.427, 2.122] (excludes zero)
- Walk-forward: 6/7 folds positive (86%), Fold 7 OOS SR 0.96
- Regime grid: 4/4 cells positive
- No structural breaks (CUSUM 0.762 < 1.36, Chow 3.07 < 8.68)
- No seasonality (monthly p=0.269, quarterly p=0.206)
- t-test: p=0.0011 **
- Decay slope: -0.372 SR/yr (still significant, but reduced from v1 -0.475)

## Quarter-by-Quarter (Extended Period)
- Q1 (2020-02 to 2021-08): SR 2.93, CAGR +66.9%
- Q2 (2021-08 to 2023-02): SR 0.46, CAGR +8.4%
- Q3 (2023-03 to 2024-09): SR 1.24, CAGR +32.2%
- Q4 (2024-09 to 2026-03): SR 0.69, CAGR +11.1%

## vs Benchmarks (Full 6.2yr Period, Fractional Shares)
| Metric | PRISM v2 | BTC B&H | SPY B&H |
|--------|----------|---------|---------|
| Sharpe | 1.239    | 0.838   | 0.741   |
| CAGR   | +27.6%   | +37.2%  | +13.3%  |
| MaxDD  | -22.6%   | -75.1%  | -31.8%  |
| Calmar | 1.224    | 0.496   | 0.417   |

## Decay Diagnosis (Motivation for v2)
- TFL-1 TSMOM IC: +0.159 -> +0.059 (slope -0.012/yr, p=0.006) DECAYING
- TFL-2 XSMOM IC: +0.056 -> -0.072 (slope -0.006/yr, p=0.043) DECAYING
- TFS IC: STABLE (improving +0.030/yr)
- CTL IC: STABLE
- CTS IC: STABLE (+0.275, rock solid)
- Template weight redistribution ATTEMPTED and REVERTED (PBO 0.250->0.500)
- Adaptive IC gating chosen as the correct mechanism

## Data Extended
- Gate.io funding: BTC/ETH from 2019-11, SOL from 2020-11, AVAX from 2020-09
- yfinance OHLCV: BTC/ETH/LINK from 2019-01
- CoinMetrics MVRV: BTC/ETH from 2019-01
- Deribit DVOL: BTC/ETH from 2021-03
- Fear & Greed: from 2018-02
- FRED/VIX/DXY: from 2019-01

## Files
- books/tfl.py, tfs.py, ctl.py, cts.py (all with adaptive IC gating + 2 new signals)
- regime/templates.py (unchanged from v1)
