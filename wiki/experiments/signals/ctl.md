# CTL Signal History
**Type:** experiments  **Updated:** 2026-04-13  
**Tags:** #ctl #ic #signal #experiments

## Summary
CTL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0232 → 0.0990. 37 experiments specifically targeted this book.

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
| 0 | [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | -0.118200 |
| 1 | [v4-s15-1] CT transition gating: mvrv_zscore (level*14d_pct_ | -0.114000 |
| 7 | [v4-s15-2] CT bug fix: recession_momentum sign fix (IC was - | 0.057000 |
| 7 | [v4-s15-3] FC dead-weight ablation: funding_carry (IC=-0.036 | 0.057398 |
| 7 | [v4-s15-4] TF ablation: tsmom_63d prior_weight 2.0→0.0; 63d  | 0.057398 |
| 7 | [v4-s16-1] TF ablation: oi_momentum (14d window too slow at  | 0.057398 |
| 7 | [v4-s16-2] CT ablation: oi_exhaustion (90d OI pct-rank fires | 0.070453 |
| 3 | [v4-s16-3] CT funding_extreme gate: 14d→21d momentum window  | 0.072889 |
| 3 | [v4-s16-4] CT mvrv_zscore gate: 14d→21d momentum (gate horiz | 0.074283 |
| 0 | [v4-s17-0] TF IC horizon 5d→14d (natural horizon; IC decay p | 0.074283 |
| 0 | [v4-s17-1] TF oi_momentum re-enabled (prior_weight 0.0->2.0) | 0.074283 |
| 0 | [v4-s17-2] TF oi_momentum EWM smoothing (span=3); reduces HI | 0.074283 |
| 0 | [v4-s17-4] TF btc_leadlag 3d EWM smoothing + oi_momentum cli | 0.074283 |
| 0 | [v4-s17-5] CT dvol_fear normalization span 252->504 (2yr bas | 0.077224 |
| 0 | [v4-s17-6] CT funding_extreme normalization span 252->504 (2 | 0.073196 |
| 0 | [v4-s17-7] FC vrp normalization span 252->504 (2yr baseline; | 0.073196 |
| 0 | CT mvrv_fd: fractionally-differenced MVRV (d=0.4) replaces r | 0.082402 |
| 0 | FC VRP frac_diff (d=0.4): fractionally-differenced VRP achie | 0.082402 |
| 0 | FC funding_momentum EWM smoothing (span=3) before 28d diff:  | 0.082402 |
| 0 | CT mvrv_zscore percentile rank (252d): stationary bounded [0 | 0.079436 |
| 0 | TF vol_dispersion Parkinson vol window 21d->14d: horizon-mat | 0.079436 |
| 0 | TF tsmom_21d EWM smoothing (span=3): smoothed return before  | 0.079436 |
| 0 | TF oi_momentum EWM span 3->5: more smoothing of 14d OI pct_c | 0.079436 |
| 0 | TF oi_momentum EWM span 5->7: additional smoothing; TF IC +0 | 0.079436 |
| 0 | TF oi_momentum EWM span 7->10: TF IC +0.048->+0.049; composi | 0.079436 |
| 0 | [v4-s18-38] CT funding_divergence EWM smooth (span=3) before | 0.079017 |
| 0 | [v4-s18-42] FC funding_persistence EWM smooth (span=3) after | 0.079017 |
| 0 | [v4-s18-46] FC VRP frac_diff clip at +-5: FC IC +0.0001; avg | 0.079017 |
| 0 | [v4-s18-53] CT mvrv percentile rank 252d->126d: CT IC +0.079 | 0.083098 |
| 0 | [v4-s18-54] CT mvrv percentile rank 126d->84d: CT IC +0.083- | 0.086802 |
| 0 | [v4-s18-57] CT funding_extreme 14d->7d avg: CT IC +0.087->+0 | 0.089342 |
| 0 | [v4-s18-61] TF tsmom_21d EWM span 3->5: TF IC +0.049->+0.051 | 0.089342 |
| 0 | [v4-s18-64] FC funding_stability EWM (span=3) before 28d std | 0.089342 |
| 0 | [v4-s18-65] FC funding_stability EWM span 3->5 before std: F | 0.089342 |
| 0 | [v4-s18-66] FC funding_stability EWM span 5->7 before std: F | 0.089342 |
| 0 | [v4-s18-70] FC funding_momentum EWM (span=3) after 28d diff: | 0.089342 |
| 0 | [v4-s18-71] CT recession_momentum VIX EWM smooth (span=3) be | 0.090462 |
| 0 | [v4-s18-72] CT recession_momentum VIX EWM span 3->5: CT IC + | 0.090747 |
| 0 | [v4-s18-73] CT recession_momentum VIX EWM span 5->7: CT IC + | 0.091014 |
| 0 | [v4-s18-74] CT recession_momentum VIX EWM span 7->10: avg_co | 0.090985 |
| 0 | [v4-s18-77] CT recession_momentum DXY EWM (span=5) before 21 | 0.096534 |
| 0 | [v4-s18-79] CT DXY EWM span 5->7: CT IC +0.097->+0.099; comp | 0.099035 |
| 0 | [v4-s18-85] TF oi_momentum pre-smooth raw OI (span=3) before | 0.099035 |
| 0 | [10-asset-baseline] Universe expanded 5->10 assets (PHASE1_S | 0.099035 |
| 0 | [10-asset-baseline-corrected] No-Hurst baseline; Hurst=0.3 w | 0.099035 |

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
| [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | keep | v4 migration; veto gate FAILED (CT IC < 0 at 21d); composite -0.092 |
| [v4-s17-12] TF btc_leadlag window 7d->14d: TF IC +0.0003 but | discard | [v4-s17-12] TF btc_leadlag window 7d->14d: TF IC +0.0003 but corr +0.005 (14d BT |
| [v4-s18-56] CT mvrv gate momentum 21d->14d: CT IC -0.002; co | discard | [v4-s18-56] CT mvrv gate momentum 21d->14d: CT IC -0.002; composite 0.029287 < p |

## Cross-references
- [[architecture/signal_books]]
- [[experiments/sessions/session_01]]
- [[experiments/sessions/session_02]]
- [[experiments/sessions/session_03]]
- [[experiments/sessions/session_04]]
- [[experiments/sessions/session_05]]
- [[experiments/sessions/session_06]]
- [[experiments/sessions/session_07]]