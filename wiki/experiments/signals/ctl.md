# CTL Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #ctl #ic #signal #experiments

## Summary
CTL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0232 → 0.0249. 34 experiments specifically targeted this book.

## IC Progression (kept experiments)

| Experiment | Description | IC |
|------------|-------------|----|
| 0 | baseline: 4 books as-built, no signal expansion yet | 0.023232 |
| 2 | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | 0.023232 |
| 1 | CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027 | 0.027383 |
| 1 | TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg | 0.027383 |
| 1 | TFL-4 volume-trend replaces breadth: asset-specific, avg_cor | 0.027383 |
| 1 | TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | 0.027383 |
| 2 | CTS-3 OI exhaustion at price highs: replaces L/S leverage pr | 0.027383 |
| 1 | CTS-1 window 63d->252d: annual context reduces persistent bu | 0.027383 |
| 2 | CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.02 | 0.030254 |
| 2 | TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037 | 0.030254 |
| 2 | CTS-4 recession prob momentum replaces DVOL complacency: CTS | 0.025004 |
| 2 | CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0 | 0.025004 |
| 2 | CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr  | 0.025004 |
| 2 | CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMP | 0.023891 |
| 2 | TFS-1 momentum reversal gating (pos->neg transition): TFS IC | 0.023891 |
| 5 | TFL-1 autocorrelation trend confirmation: 20d autocorr scale | 0.023891 |
| 5 | CTS mean-reversion regime scaling: inverse 20d autocorr ampl | 0.023891 |
| 5 | CTL vol-dispersion regime scaling: cross-asset Parkinson vol | 0.024605 |
| 5 | TFL vol-dispersion regime scaling: amplifies during cross-as | 0.024605 |
| 5 | TFS vol-dispersion: trend-follow benefits from asset-specifi | 0.024605 |
| 0 | v2 baseline: re-eval under book-specific IC horizons (tfl:7d | 0.024605 |
| 12 | CTS momentum suppression gate: suppress during strong uptren | 0.024605 |
| 11 | TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite | 0.024605 |
| 1 | CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, co | 0.024840 |
| 14 | CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD  | 0.024840 |
| 14 | TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984- | 0.024840 |
| 5 | Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, port | 0.024840 |
| 3 | CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, av | 0.028021 |
| 1 | TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0 | 0.024840 |
| 1 | TFS mean-reversion autocorrelation scaling: TFS IC +0.0002,  | 0.024840 |
| 8 | CTL vol term structure inversion scaling: CTL IC +0.0001, co | 0.024928 |
| 1 | CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231,  | 0.024928 |

## CTL-Targeted Experiments

| Description | Status | Rationale |
|-------------|--------|-----------|
| replace CTL-4 DVOL with Fear&Greed extreme: market-wide sign | discard | replace CTL-4 DVOL with Fear&Greed extreme: market-wide signal increased avg_cor |
| TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | keep | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL), composite +0.004 |
| CTL-4 negative TSMOM reversal: abs(r) penalizes anti-corr sa | discard | CTL-4 negative TSMOM reversal: abs(r) penalizes anti-corr same as positive corr; |
| CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027 | keep | CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027, composite +0.001 |
| TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | keep | TFS-3 asset-specific price-vs-63dMA: replaces market-wide breadth, TFS IC -0.009 |
| CTL-4 Parkinson vol spike (7d/21d ratio) replaces DVOL VRP:  | discard | CTL-4 Parkinson vol spike (7d/21d ratio) replaces DVOL VRP: CTL IC 0.027->-0.008 |
| CTL-4 VIX fear (all assets) replaces DVOL VRP: CTL IC 0.027- | discard | CTL-4 VIX fear (all assets) replaces DVOL VRP: CTL IC 0.027->0.038 but avg_corr  |
| CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.02 | keep | CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.027->0.030, avg_corr u |
| CTL alt weight redistribution: NO EFFECT — proportional redi | discard | CTL alt weight redistribution: NO EFFECT — proportional redistribution is monoto |
| CTL max() combination: NO EFFECT — max and weighted sum prod | discard | CTL max() combination: NO EFFECT — max and weighted sum produce same rank order  |
| CTL-3 F&G sentiment velocity (all assets): market-wide commo | discard | CTL-3 F&G sentiment velocity (all assets): market-wide common factor, avg_corr 0 |
| CTL-3 F&G sentiment velocity (BTC/ETH only): still correlate | discard | CTL-3 F&G sentiment velocity (BTC/ETH only): still correlates with price momentu |
| CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMP | keep | CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMPROVEMENT investigate |
| CTL-2 z-score recovery gating: CTL IC +0.003 but avg_corr +0 | discard | CTL-2 z-score recovery gating: CTL IC +0.003 but avg_corr +0.003, net -0.001 |
| CTL vol-regime scaling (30d/90d Parkinson): CTL IC +0.0002 b | discard | CTL vol-regime scaling (30d/90d Parkinson): CTL IC +0.0002 but avg_corr +0.0004, |
| CTL mean-reversion amplification: CTL already event-driven v | discard | CTL mean-reversion amplification: CTL already event-driven via transition gating |
| CTL vol-dispersion regime scaling: cross-asset Parkinson vol | keep | CTL vol-dispersion regime scaling: cross-asset Parkinson vol dispersion amplifie |
| CTL-3 F&G gating: over-filters already-sparse liquidation si | discard | CTL-3 F&G gating: over-filters already-sparse liquidation signal, CTL IC -0.003  |
| v2 baseline: re-eval under book-specific IC horizons (tfl:7d | keep | v2 baseline: re-eval under book-specific IC horizons (tfl:7d tfs:3d ctl:7d cts:2 |
| CTL carry scaling from neg funding: CTL IC -0.00006 (carry a | discard | CTL carry scaling from neg funding: CTL IC -0.00006 (carry already captured in C |
| CTL BTC contagion suppression for alts: CTL IC -0.00025, rem | discard | CTL BTC contagion suppression for alts: CTL IC -0.00025, removes real capitulati |
| CTL BTC lead-lag for alts: CTL IC -0.0002 (contrarian signal | discard | CTL BTC lead-lag for alts: CTL IC -0.0002 (contrarian signals are about DIVERGEN |
| CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, co | keep | CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, composite +0.00010 |
| CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, av | keep | CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, avg_corr -0.027, compo |
| CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite | discard | CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite) but CPCV -13.3pp f |
| F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-compone | discard | F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), ne |
| CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr | discard | CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr -0.005 but mean_ic  |
| CTL vol term structure inversion scaling: CTL IC +0.0001, co | keep | CTL vol term structure inversion scaling: CTL IC +0.0001, composite +0.00002 |
| CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_cor | discard | CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_corr +0.00008, net -0.0 |
| CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agre | discard | CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agreement modulation for |
| CTL signal-agreement modulation: Sharpe -0.088, CTL contrari | discard | Suppressing CTL when it opposes others removes its most valuable fires — contrar |
| VRP (DVOL-RV) as CTL scaler: CTL IC -0.0001, negligible effe | discard | Pattern #20 confirmed: VRP doesn't add value in any form |
| CTL signal-agreement modulation (combiner): Sharpe 1.64->1.5 | discard | Answers open question: modulation incompatible with contrarian books |
| Directional CUSUM gating (CTL neg-only, CTS pos-only): Sharp | discard | Symmetric CUSUM is correctly designed — both books need all events |

## Cross-references
- [[architecture/signal_books]]
- [[experiments/sessions/session_01]]
- [[experiments/sessions/session_02]]
- [[experiments/sessions/session_03]]
- [[experiments/sessions/session_04]]
- [[experiments/sessions/session_05]]
- [[experiments/sessions/session_06]]
- [[experiments/sessions/session_07]]