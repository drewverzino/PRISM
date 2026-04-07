# Universe Expansion Research
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #universe #expansion #5-asset

## Summary
====================================================================== | PRISM UNIVERSE EXPANSION IC DIAGNOSTIC � SUMMARY

## Full Output

```
======================================================================
PRISM UNIVERSE EXPANSION IC DIAGNOSTIC � SUMMARY
======================================================================
IS period  : 2022-01-01 to 2025-03-13
Candidates : ['ATOM', 'DOGE', 'DOT', 'FIL', 'LTC', 'NEAR', 'TRX', 'XRP', 'OP', 'UNI']
Veto gates : TFL IC@7d >= 0 / TFS IC@3d >= 0 / corr_inc < 0.05

GATE RESULTS
----------------------------------------
  G1 TFL mean IC @7d  : +0.0085  PASS
  G2 TFS mean IC @3d  : -0.0107  FAIL
  G3 max corr_inc     : +0.0022  PASS
  Existing avg_corr   : 0.1917

  PASS (2): ['ATOM', 'NEAR']
  HOLD (8): ['DOGE', 'DOT', 'FIL', 'LTC', 'TRX', 'XRP', 'OP', 'UNI']

PER-CANDIDATE TABLE (sorted by mean_ic desc)
----------------------------------------
  XRP    TFL=  +0.0639  TFS=  -0.0057  CTL=  +0.0481  CTS=  +0.1444  corr_inc= -0.0088  vol=$+3308.5000M  HOLD
  DOGE   TFL=  -0.0122  TFS=  -0.0000  CTL=  +0.0048  CTS=  +0.2061  corr_inc= -0.0025  vol=$+304.6000M  HOLD
  NEAR   TFL=  +0.1017  TFS=  +0.0147  CTL=  +0.0163  CTS=  +0.0650  corr_inc= -0.0003  vol=$+2502.1000M  PASS
  DOT    TFL=  +0.0417  TFS=  -0.0098  CTL=  +0.0180  CTS=  +0.1157  corr_inc= +0.0022  vol=$+4286.7000M  HOLD
  ATOM   TFL=  +0.0992  TFS=  +0.0103  CTL=  +0.0181  CTS=  +0.0328  corr_inc= -0.0004  vol=$+5194.8000M  PASS
  FIL    TFL=  -0.0561  TFS=  +0.0317  CTL=  -0.0340  CTS=  +0.1790  corr_inc= +0.0020  vol=$+2342.0000M  HOLD
  UNI    TFL=  -0.0218  TFS=  +0.0136  CTL=  +0.0100  CTS=  +0.0755  corr_inc= -0.0223  vol=$ +0.0000M  HOLD
  OP     TFL=  +0.0305  TFS=  -0.0058  CTL=  -0.0062  CTS=  +0.0283  corr_inc= -0.0138  vol=$+411.6000M  HOLD
        DATA: starts 2022-03-14
  TRX    TFL=  -0.0312  TFS=  -0.0971  CTL=  +0.0224  CTS=  +0.1151  corr_inc= -0.0298  vol=$+66.7000M  HOLD
  LTC    TFL=  -0.1302  TFS=  -0.0592  CTL=  +0.0343  CTS=  +0.1377  corr_inc= -0.0023  vol=$+54044.3000M  HOLD

CTL LIMITATION NOTE
----------------------------------------
  CTL-1 (MVRV) and CTL-4 (VIX): BTC/ETH only.
  All candidates use 2-component CTL (C2 extreme funding + C3 liquidation).
  CTL IC column is informational only � NOT used as a veto gate.

METHODOLOGY
----------------------------------------
  IC = Spearman rank correlation of signal vs h-day forward return.
  IS period = first 80% of BTC data (matches evaluate.py).
  TFL: production TFLBook over 15-asset combined universe.
  TFS: component blend bypassing _TFS_SYMBOLS gate.
  CTL: production CTLBook; alts auto-degrade to 2-component.
  CTS: 3-component blend (C2+C3+C4) bypassing _CTS_SYMBOLS gate.
  avg_corr_vs_ref: mean pairwise |corr| between candidate signal and
                   BTC/ETH/SOL book blends.
  corr_inc: avg_corr(existing + candidate) - avg_corr(existing).
======================================================================
```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_universe_expansion.md

**Decision (2026-04-06): CONCLUDED. 5-asset universe retained. Do not revisit without architectural changes.**

DEFAULT_SYMBOLS is `["BTC", "ETH", "SOL", "AVAX", "LINK"]` — confirmed reverted on master.
All expansion code lives in worktree `claude/happy-heyrovsky` — NOT merged to master.
Scripts: `analysis/universe_expansion/` (full_pipeline_comparison.py, per_book_gating.py).

## Data infrastructure (in master — complete regardless of expansion decision)

Shotgun pull completed 2026-04-06. 15 candidates confirmed via Gate.io (642 active USDT perp contracts).
All data in `prism.db` (2022-01-01 to 2026-01-01). `YF_SYMBOL_MAP` has 21 entries; `GATE_SYMBOL_MAP` has 20.
MATIC_USDT is dead — rebranded to POL_USDT (Sep 2024).

FULL-tier (spot + perps ≤ 2022-07): ATOM, DOGE, DOT, FIL, LTC, NEAR, OP, TRX, UNI, XRP.
LIMITED-tier (launch after mid-2022): APT, ARB, SUI, POL.
ADA: Gate funding only from 2025-10-04 (90 days).

## IC diagnostics (IS, 2022-01-01 to ~Aug 2025)

| Asset | TFL IC (28d) | TFS IC (3d) | CTL IC (14d) | CTS IC (28d) | Verdict |
|-------|-------------|------------|-------------|-------------|---------|
| ATOM  | +0.133      | +0.010     | +0.018      | +0.033      | Pass 4/4 |
| NEAR  | +0.102 (7d) | +0.015     | +0.016      | +0.065      | Pass 4/4 |
| XRP   | +0.064      | -0.006     | +0.048      | +0.144      | Pass 3/4 (TFS miss) |
| DOT   | -0.074      | -0.010     | +0.018      | +0.116      | Pass 2/4 (TFL anti-pred) |
| LTC, TRX, DOGE, FIL, OP, UNI | mixed/negative | — | — | — | Rejected |

IC was necessary but not sufficient. Portfolio-level results all degraded.

## Full pipeline comparison (6 configs, 152 IS weeks, full RiskManager + tiered costs + CUSUM)

| Config | N | Sharpe | CAGR | MaxDD | Calmar | Vol | dSharpe |
|--------|---|--------|------|-------|--------|-----|---------|
| baseline_5      | 5 | 1.466 | 28.8% | -15.6% | 1.846 | 18.4% | — |
| add_xrp_6       | 6 | 1.287 | 28.3% | -17.2% | 1.642 | 21.1% | -0.18 |
| tier1_7         | 7 | 0.677 | 14.1% | -27.6% | 0.510 | 23.7% | -0.79 |
| conservative_6  | 6 | 0.673 | 12.4% | -24.9% | 0.500 | 20.7% | -0.79 |
| gated_9         | 9 | 0.442 |  8.8% | -40.6% | 0.218 | 30.1% | -1.02 |
| no_avax_8       | 8 | 0.432 |  8.2% | -36.8% | 0.224 | 27.5% | -1.03 |

Cliff is sharp: any config with ≥7 assets collapses Sharpe below 0.68 regardless of per-book gating.
Per-book gating tested (ATOM/NEAR from TFS; DOT from TFL+TFS; XRP from TFS). Still failed.

## Root causes

1. **Tail correlation amplification** — new alts have high conditional BTC beta in stress; rolling-30d rho understates it; vol-targeting divisor can't compensate fast enough
2. **Vol budget dilution** — realized vol 18.4% (baseline) → 30.1% (9 assets); gross notional increases without diversification benefit; RiskManager triggers earlier delevering
3. **Book coverage asymmetry** — no MVRV/DVOL for new assets; CTL-1, CTL-4, CTS-1 return NaN; contrarian books run on 2-3 components instead of 4
4. **Regime signal dilution** — HMM/rule-based regime is BTC-anchored; more assets add noise to position sizing without improving timing

**Why:** PRISM's architecture is high-conviction and concentrated by design. Adding assets draws from the same vol budget, competes for gross leverage, and introduces data gaps that degrade multi-component books.

## Required architectural changes before any expansion

- Alt-specific book with MVRV substitutes and on-chain alts data
- Funding and liquidation history ≥ 2 years for new assets
- Portfolio constructor with explicit tail correlation modeling (not rolling-30d average)

## XRP: only viable candidate

`add_xrp_6` stays within MaxDD target (-17.2% vs -15.6% baseline). XRP CTS IC is +0.144 (very strong).
TFS exclusion gate (IC -0.006) already in worktree `claude/happy-heyrovsky`.
**Before including XRP:** run CPCV on 6-asset config, verify PBO < 0.30. IS result alone insufficient.
**How to apply:** Do not add XRP to master without CPCV validation. No partial deployment.
