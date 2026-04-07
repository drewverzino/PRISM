# TFL Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #tfl #ic #signal #experiments

## Summary
TFL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0672 → 0.0698. 21 experiments specifically targeted this book.

## IC Progression (kept experiments)

| Experiment | Description | IC |
|------------|-------------|----|
| 0 | baseline: 4 books as-built, no signal expansion yet | 0.067203 |
| 2 | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | 0.063270 |
| 1 | CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027 | 0.063270 |
| 1 | TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg | 0.063722 |
| 1 | TFL-4 volume-trend replaces breadth: asset-specific, avg_cor | 0.061014 |
| 1 | TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | 0.061014 |
| 2 | CTS-3 OI exhaustion at price highs: replaces L/S leverage pr | 0.061014 |
| 1 | CTS-1 window 63d->252d: annual context reduces persistent bu | 0.061014 |
| 2 | CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.02 | 0.061014 |
| 2 | TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037 | 0.061014 |
| 2 | CTS-4 recession prob momentum replaces DVOL complacency: CTS | 0.061705 |
| 2 | CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0 | 0.061705 |
| 2 | CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr  | 0.061705 |
| 2 | CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMP | 0.061705 |
| 2 | TFS-1 momentum reversal gating (pos->neg transition): TFS IC | 0.061705 |
| 5 | TFL-1 autocorrelation trend confirmation: 20d autocorr scale | 0.062254 |
| 5 | CTS mean-reversion regime scaling: inverse 20d autocorr ampl | 0.062254 |
| 5 | CTL vol-dispersion regime scaling: cross-asset Parkinson vol | 0.062254 |
| 5 | TFL vol-dispersion regime scaling: amplifies during cross-as | 0.063994 |
| 5 | TFS vol-dispersion: trend-follow benefits from asset-specifi | 0.063994 |
| 0 | v2 baseline: re-eval under book-specific IC horizons (tfl:7d | 0.063994 |
| 12 | CTS momentum suppression gate: suppress during strong uptren | 0.063994 |
| 11 | TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite | 0.065774 |
| 1 | CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, co | 0.065774 |
| 14 | CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD  | 0.065774 |
| 14 | TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984- | 0.065774 |
| 5 | Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, port | 0.065774 |
| 3 | CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, av | 0.065774 |
| 1 | TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0 | 0.069803 |
| 1 | TFS mean-reversion autocorrelation scaling: TFS IC +0.0002,  | 0.069803 |
| 8 | CTL vol term structure inversion scaling: CTL IC +0.0001, co | 0.069803 |
| 1 | CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231,  | 0.069803 |

## TFL-Targeted Experiments

| Description | Status | Rationale |
|-------------|--------|-----------|
| TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more | discard | TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more momentum = more TFL |
| TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | keep | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL), composite +0.004 |
| TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg | keep | TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg_corr 0.346->0.316 ( |
| TFL-4 volume-trend replaces breadth: asset-specific, avg_cor | keep | TFL-4 volume-trend replaces breadth: asset-specific, avg_corr 0.316->0.294 (mark |
| CTS-4 volume exhaustion replaces Google Trends: shares vol z | discard | CTS-4 volume exhaustion replaces Google Trends: shares vol z-score with TFL-4 (a |
| TFL-1 autocorrelation trend confirmation: 20d autocorr scale | keep | TFL-1 autocorrelation trend confirmation: 20d autocorr scales TSMOM, TFL IC +0.0 |
| TFL-2 XSMOM autocorrelation: TFL IC +0.0016 but avg_corr +0. | discard | TFL-2 XSMOM autocorrelation: TFL IC +0.0016 but avg_corr +0.0015 (momentum commo |
| TFL vol-dispersion regime scaling: amplifies during cross-as | keep | TFL vol-dispersion regime scaling: amplifies during cross-asset divergence, TFL  |
| XSMOM return dispersion: suppresses XSMOM during correlated  | discard | XSMOM return dispersion: suppresses XSMOM during correlated trends (when XSMOM i |
| v2 baseline: re-eval under book-specific IC horizons (tfl:7d | keep | v2 baseline: re-eval under book-specific IC horizons (tfl:7d tfs:3d ctl:7d cts:2 |
| TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite | keep | TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite +0.00045, zero new  |
| TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_ | discard | TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_corr +0.027 (signal  |
| CTS-TFL conflict suppression in combiner: Tier3 Sharpe -0.01 | discard | Suppressing CTS when TFL disagrees reduces drawdowns but costs more in returns |
| TFL signal dampening (0.05 threshold): TFL IC -0.0009, small | discard | TFL fires 99.6pct of days; small daily changes carry genuine information at 7d h |
| TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0 | keep | TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0.003, composite +0.0 |
| CTS per-asset momentum context scaling: CTS IC -0.002, avg_c | discard | CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum |
| TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, seco | discard | TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, second derivative noisie |
| TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031  | discard | TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap  |
| TFL OI-funding agreement scaling: TFL IC -0.0017, disagreeme | discard | TFL OI-funding agreement scaling: TFL IC -0.0017, disagreement suppression costs |
| Alt TSMOM weight rebalance (0.30/0.35/0.35 for SOL/AVAX/LINK | discard | Dobrynskaya reversal theory doesn't hold at this cadence |
| Copper/gold ratio as TFL scaler: zero effect (+0.000006 IC), | discard | Wave 1 confirmed: macro signals don't improve crypto signal IC |

## Cross-references
- [[architecture/signal_books]]
- [[experiments/sessions/session_01]]
- [[experiments/sessions/session_02]]
- [[experiments/sessions/session_03]]
- [[experiments/sessions/session_04]]
- [[experiments/sessions/session_05]]
- [[experiments/sessions/session_06]]
- [[experiments/sessions/session_07]]