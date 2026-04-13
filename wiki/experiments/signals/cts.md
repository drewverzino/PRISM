# CTS Signal History
**Type:** experiments  **Updated:** 2026-04-13  
**Tags:** #cts #ic #signal #experiments

## Summary
CTS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0629 → 0.0432. 38 experiments specifically targeted this book.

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
| 0 | [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | 0.023400 |
| 1 | [v4-s15-1] CT transition gating: mvrv_zscore (level*14d_pct_ | 0.023400 |
| 7 | [v4-s15-2] CT bug fix: recession_momentum sign fix (IC was - | 0.023400 |
| 7 | [v4-s15-3] FC dead-weight ablation: funding_carry (IC=-0.036 | 0.042064 |
| 7 | [v4-s15-4] TF ablation: tsmom_63d prior_weight 2.0→0.0; 63d  | 0.042064 |
| 7 | [v4-s16-1] TF ablation: oi_momentum (14d window too slow at  | 0.042064 |
| 7 | [v4-s16-2] CT ablation: oi_exhaustion (90d OI pct-rank fires | 0.042064 |
| 3 | [v4-s16-3] CT funding_extreme gate: 14d→21d momentum window  | 0.042064 |
| 3 | [v4-s16-4] CT mvrv_zscore gate: 14d→21d momentum (gate horiz | 0.042064 |
| 0 | [v4-s17-0] TF IC horizon 5d→14d (natural horizon; IC decay p | 0.042064 |
| 0 | [v4-s17-1] TF oi_momentum re-enabled (prior_weight 0.0->2.0) | 0.042064 |
| 0 | [v4-s17-2] TF oi_momentum EWM smoothing (span=3); reduces HI | 0.042064 |
| 0 | [v4-s17-4] TF btc_leadlag 3d EWM smoothing + oi_momentum cli | 0.042064 |
| 0 | [v4-s17-5] CT dvol_fear normalization span 252->504 (2yr bas | 0.042064 |
| 0 | [v4-s17-6] CT funding_extreme normalization span 252->504 (2 | 0.042064 |
| 0 | [v4-s17-7] FC vrp normalization span 252->504 (2yr baseline; | 0.042100 |
| 0 | CT mvrv_fd: fractionally-differenced MVRV (d=0.4) replaces r | 0.042100 |
| 0 | FC VRP frac_diff (d=0.4): fractionally-differenced VRP achie | 0.043967 |
| 0 | FC funding_momentum EWM smoothing (span=3) before 28d diff:  | 0.044415 |
| 0 | CT mvrv_zscore percentile rank (252d): stationary bounded [0 | 0.044415 |
| 0 | TF vol_dispersion Parkinson vol window 21d->14d: horizon-mat | 0.044415 |
| 0 | TF tsmom_21d EWM smoothing (span=3): smoothed return before  | 0.044415 |
| 0 | TF oi_momentum EWM span 3->5: more smoothing of 14d OI pct_c | 0.044415 |
| 0 | TF oi_momentum EWM span 5->7: additional smoothing; TF IC +0 | 0.044415 |
| 0 | TF oi_momentum EWM span 7->10: TF IC +0.048->+0.049; composi | 0.044415 |
| 0 | [v4-s18-38] CT funding_divergence EWM smooth (span=3) before | 0.044415 |
| 0 | [v4-s18-42] FC funding_persistence EWM smooth (span=3) after | 0.043862 |
| 0 | [v4-s18-46] FC VRP frac_diff clip at +-5: FC IC +0.0001; avg | 0.043975 |
| 0 | [v4-s18-53] CT mvrv percentile rank 252d->126d: CT IC +0.079 | 0.043975 |
| 0 | [v4-s18-54] CT mvrv percentile rank 126d->84d: CT IC +0.083- | 0.043975 |
| 0 | [v4-s18-57] CT funding_extreme 14d->7d avg: CT IC +0.087->+0 | 0.043975 |
| 0 | [v4-s18-61] TF tsmom_21d EWM span 3->5: TF IC +0.049->+0.051 | 0.043975 |
| 0 | [v4-s18-64] FC funding_stability EWM (span=3) before 28d std | 0.045552 |
| 0 | [v4-s18-65] FC funding_stability EWM span 3->5 before std: F | 0.046301 |
| 0 | [v4-s18-66] FC funding_stability EWM span 5->7 before std: F | 0.046929 |
| 0 | [v4-s18-70] FC funding_momentum EWM (span=3) after 28d diff: | 0.046369 |
| 0 | [v4-s18-71] CT recession_momentum VIX EWM smooth (span=3) be | 0.046369 |
| 0 | [v4-s18-72] CT recession_momentum VIX EWM span 3->5: CT IC + | 0.046369 |
| 0 | [v4-s18-73] CT recession_momentum VIX EWM span 5->7: CT IC + | 0.046369 |
| 0 | [v4-s18-74] CT recession_momentum VIX EWM span 7->10: avg_co | 0.046369 |
| 0 | [v4-s18-77] CT recession_momentum DXY EWM (span=5) before 21 | 0.043200 |
| 0 | [v4-s18-79] CT DXY EWM span 5->7: CT IC +0.097->+0.099; comp | 0.043200 |
| 0 | [v4-s18-85] TF oi_momentum pre-smooth raw OI (span=3) before | 0.043200 |
| 0 | [10-asset-baseline] Universe expanded 5->10 assets (PHASE1_S | 0.043200 |
| 0 | [10-asset-baseline-corrected] No-Hurst baseline; Hurst=0.3 w | 0.043200 |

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
| [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | keep | v4 migration; veto gate FAILED (CT IC < 0 at 21d); composite -0.092 |
| [v4-s18-65] FC funding_stability EWM span 3->5 before std: F | keep | Progressive smoothing: span=3 (S18-64) -> span=5 (S18-65); diminishing returns;  |
| [v4-s18-71] CT recession_momentum VIX EWM smooth (span=3) be | keep | EWM smoothing VIX removes single-day spikes; for 21d contrarian IC, sustained ma |
| [v4-s18-85] TF oi_momentum pre-smooth raw OI (span=3) before | keep | Pre-smoothing OI before pct_change removes spike-driven pct_change extremes; dif |

## Cross-references
- [[architecture/signal_books]]
- [[experiments/sessions/session_01]]
- [[experiments/sessions/session_02]]
- [[experiments/sessions/session_03]]
- [[experiments/sessions/session_04]]
- [[experiments/sessions/session_05]]
- [[experiments/sessions/session_06]]
- [[experiments/sessions/session_07]]