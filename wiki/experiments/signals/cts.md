# CTS Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #cts #ic #signal #experiments

## Summary
CTS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0629 → 0.1160. 34 experiments specifically targeted this book.

## IC Progression (kept experiments)

| Experiment | Description | IC |
|------------|-------------|----|
| 0 | baseline: 4 books as-built, no signal expansion yet | -0.062868 |
| 2 | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | -0.062868 |
| 1 | CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027 | -0.062868 |
| 1 | TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg | -0.062868 |
| 1 | TFL-4 volume-trend replaces breadth: asset-specific, avg_cor | -0.062868 |
| 1 | TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | -0.062868 |
| 2 | CTS-3 OI exhaustion at price highs: replaces L/S leverage pr | -0.064233 |
| 1 | CTS-1 window 63d->252d: annual context reduces persistent bu | -0.058839 |
| 2 | CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.02 | -0.058839 |
| 2 | TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037 | -0.058839 |
| 2 | CTS-4 recession prob momentum replaces DVOL complacency: CTS | -0.010683 |
| 2 | CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0 | 0.021808 |
| 2 | CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr  | 0.074111 |
| 2 | CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMP | 0.074111 |
| 2 | TFS-1 momentum reversal gating (pos->neg transition): TFS IC | 0.074111 |
| 5 | TFL-1 autocorrelation trend confirmation: 20d autocorr scale | 0.074111 |
| 5 | CTS mean-reversion regime scaling: inverse 20d autocorr ampl | 0.075174 |
| 5 | CTL vol-dispersion regime scaling: cross-asset Parkinson vol | 0.075174 |
| 5 | TFL vol-dispersion regime scaling: amplifies during cross-as | 0.075174 |
| 5 | TFS vol-dispersion: trend-follow benefits from asset-specifi | 0.075174 |
| 0 | v2 baseline: re-eval under book-specific IC horizons (tfl:7d | 0.097329 |
| 12 | CTS momentum suppression gate: suppress during strong uptren | 0.097500 |
| 11 | TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite | 0.097500 |
| 1 | CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, co | 0.097500 |
| 14 | CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD  | 0.097500 |
| 14 | TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984- | 0.097500 |
| 5 | Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, port | 0.097500 |
| 3 | CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, av | 0.097329 |
| 1 | TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0 | 0.082922 |
| 1 | TFS mean-reversion autocorrelation scaling: TFS IC +0.0002,  | 0.082922 |
| 8 | CTL vol term structure inversion scaling: CTL IC +0.0001, co | 0.082922 |
| 1 | CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231,  | 0.115994 |

## CTS-Targeted Experiments

| Description | Status | Rationale |
|-------------|--------|-----------|
| CTS-3 L/S momentum: L/S pct_change correlated with price mom | discard | CTS-3 L/S momentum: L/S pct_change correlated with price momentum, avg_corr 0.34 |
| TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | keep | TFS-3 asset-specific price-vs-63dMA: replaces market-wide breadth, TFS IC -0.009 |
| CTS-3 OI exhaustion at price highs: replaces L/S leverage pr | keep | CTS-3 OI exhaustion at price highs: replaces L/S leverage proxy, avg_corr 0.289- |
| CTS-1 window 63d->252d: annual context reduces persistent bu | keep | CTS-1 window 63d->252d: annual context reduces persistent bull-market firing, CT |
| CTS-2 peak-and-reversal funding: fires at temporary funding  | discard | CTS-2 peak-and-reversal funding: fires at temporary funding dips during bull mar |
| CTS-4 volume exhaustion replaces Google Trends: shares vol z | discard | CTS-4 volume exhaustion replaces Google Trends: shares vol z-score with TFL-4 (a |
| CTS gate 2/4 scaling 0.30->0.10: NO EFFECT — Spearman rank I | discard | CTS gate 2/4 scaling 0.30->0.10: NO EFFECT — Spearman rank IC is scale-invariant |
| CTS gate 2/4->0: CTS IC -0.059->-0.088 (selecting for strong | discard | CTS gate 2/4->0: CTS IC -0.059->-0.088 (selecting for strongest=most wrong signa |
| CTS-4 recession prob momentum replaces DVOL complacency: CTS | keep | CTS-4 recession prob momentum replaces DVOL complacency: CTS IC -0.059->-0.011,  |
| CTS-2 TIPS yield momentum replaces sustained funding: TIPS c | discard | CTS-2 TIPS yield momentum replaces sustained funding: TIPS correlates with DXY,  |
| CTS min()->weighted avg combination: similar rank orderings  | discard | CTS min()->weighted avg combination: similar rank orderings due to activation ga |
| CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0 | keep | CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0.196->0.193 |
| CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr  | keep | CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr 0.193->0.187 |
| CTS-3 OI exhaustion + price reversal gate: CTS IC 0.074->0.0 | discard | CTS-3 OI exhaustion + price reversal gate: CTS IC 0.074->0.059 (too restrictive  |
| CTS mean-reversion regime scaling: inverse 20d autocorr ampl | keep | CTS mean-reversion regime scaling: inverse 20d autocorr amplifies CTS in mean-re |
| TFS autocorrelation trend-break: autocorr scaling conflicts  | discard | TFS autocorrelation trend-break: autocorr scaling conflicts with TFS-1 reversal  |
| CTS vol-dispersion: CTS is BTC/ETH-only, dispersion driven b | discard | CTS vol-dispersion: CTS is BTC/ETH-only, dispersion driven by alts (not informat |
| TFS DVOL regime scaling: DVOL elevated predicts both-directi | discard | TFS DVOL regime scaling: DVOL elevated predicts both-direction moves (not specif |
| v2 baseline: re-eval under book-specific IC horizons (tfl:7d | keep | v2 baseline: re-eval under book-specific IC horizons (tfl:7d tfs:3d ctl:7d cts:2 |
| CTS weighted-avg blend replaces min-of-components: CTS IC -0 | discard | CTS weighted-avg blend replaces min-of-components: CTS IC -0.001, composite -0.0 |
| CTS activation gate 3/4->2/4: CTS IC spiked to 0.147 (SUSPIC | discard | CTS activation gate 3/4->2/4: CTS IC spiked to 0.147 (SUSPICIOUS_IC flag), too f |
| CTS momentum suppression gate: suppress during strong uptren | keep | CTS momentum suppression gate: suppress during strong uptrends (14d mom_z), comp |
| CTS vol premium scaling (DVOL-realized): +0.00001 composite, | discard | CTS vol premium scaling (DVOL-realized): +0.00001 composite, vol premium too slo |
| CTS per-book target_scale 0.25: Tier3 Sharpe -0.011 (0.878-> | discard | CTS signal normalization amplifies rare fires by 5x; reducing target was expecte |
| CTS-TFL conflict suppression in combiner: Tier3 Sharpe -0.01 | discard | Suppressing CTS when TFL disagrees reduces drawdowns but costs more in returns |
| CTS full ablation: IS Sharpe 1.05 but PBO FAILED 0.500 (veto | discard | CTS full ablation: IS Sharpe 1.05 but PBO FAILED 0.500 (veto gate). CTS provides |
| CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD  | keep | CTS opposes TFL in Choppy causing long-short cancellation; suppress CTS to 40pct |
| F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-compone | discard | F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), ne |
| CTS per-asset momentum context scaling: CTS IC -0.002, avg_c | discard | CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum |
| CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231,  | keep | CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231, PBO 0.375->0.250, BR |
| CTS weighted-avg blend replaces min-of-components: CTS IC -0 | discard | CTS weighted-avg blend replaces min-of-components: CTS IC -0.009, min selects st |
| TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0. | discard | TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides O |
| Amihud illiquidity as TFS scaler: TFS IC -0.00006, 21d rolli | discard | Different timescale mismatch — Amihud monthly vs TFS 3d |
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