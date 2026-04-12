# TFS Signal History
**Type:** experiments  **Updated:** 2026-04-12  
**Tags:** #tfs #ic #signal #experiments

## Summary
TFS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0094 → 0.0000. 23 experiments specifically targeted this book.

## IC Progression (kept experiments)

| Experiment | Description | IC |
|------------|-------------|----|
| 0 | baseline: 4 books as-built, no signal expansion yet | -0.009414 |
| 2 | TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL | -0.009414 |
| 1 | CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027 | -0.009414 |
| 1 | TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg | -0.009414 |
| 1 | TFL-4 volume-trend replaces breadth: asset-specific, avg_cor | -0.009414 |
| 1 | TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | 0.048487 |
| 2 | CTS-3 OI exhaustion at price highs: replaces L/S leverage pr | 0.048487 |
| 1 | CTS-1 window 63d->252d: annual context reduces persistent bu | 0.048487 |
| 2 | CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.02 | 0.048487 |
| 2 | TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037 | 0.015084 |
| 2 | CTS-4 recession prob momentum replaces DVOL complacency: CTS | 0.014743 |
| 2 | CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0 | 0.014743 |
| 2 | CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr  | 0.014743 |
| 2 | CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMP | 0.014743 |
| 2 | TFS-1 momentum reversal gating (pos->neg transition): TFS IC | 0.047851 |
| 5 | TFL-1 autocorrelation trend confirmation: 20d autocorr scale | 0.047851 |
| 5 | CTS mean-reversion regime scaling: inverse 20d autocorr ampl | 0.047851 |
| 5 | CTL vol-dispersion regime scaling: cross-asset Parkinson vol | 0.047851 |
| 5 | TFL vol-dispersion regime scaling: amplifies during cross-as | 0.047851 |
| 5 | TFS vol-dispersion: trend-follow benefits from asset-specifi | 0.049013 |
| 0 | v2 baseline: re-eval under book-specific IC horizons (tfl:7d | 0.066214 |
| 12 | CTS momentum suppression gate: suppress during strong uptren | 0.066214 |
| 11 | TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite | 0.066214 |
| 1 | CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, co | 0.066214 |
| 14 | CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD  | 0.066214 |
| 14 | TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984- | 0.066214 |
| 5 | Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, port | 0.066214 |
| 3 | CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, av | 0.066214 |
| 1 | TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0 | 0.048375 |
| 1 | TFS mean-reversion autocorrelation scaling: TFS IC +0.0002,  | 0.048590 |
| 8 | CTL vol term structure inversion scaling: CTL IC +0.0001, co | 0.048590 |
| 1 | CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231,  | 0.048590 |
| 0 | [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | 0.000000 |
| 1 | [v4-s15-1] CT transition gating: mvrv_zscore (level*14d_pct_ | 0.000000 |
| 7 | [v4-s15-2] CT bug fix: recession_momentum sign fix (IC was - | 0.000000 |
| 7 | [v4-s15-3] FC dead-weight ablation: funding_carry (IC=-0.036 | 0.000000 |
| 7 | [v4-s15-4] TF ablation: tsmom_63d prior_weight 2.0→0.0; 63d  | 0.000000 |
| 7 | [v4-s16-1] TF ablation: oi_momentum (14d window too slow at  | 0.000000 |
| 7 | [v4-s16-2] CT ablation: oi_exhaustion (90d OI pct-rank fires | 0.000000 |
| 3 | [v4-s16-3] CT funding_extreme gate: 14d→21d momentum window  | 0.000000 |
| 3 | [v4-s16-4] CT mvrv_zscore gate: 14d→21d momentum (gate horiz | 0.000000 |
| 0 | [v4-s17-0] TF IC horizon 5d→14d (natural horizon; IC decay p | 0.000000 |
| 0 | [v4-s17-1] TF oi_momentum re-enabled (prior_weight 0.0->2.0) | 0.000000 |
| 0 | [v4-s17-2] TF oi_momentum EWM smoothing (span=3); reduces HI | 0.000000 |
| 0 | [v4-s17-4] TF btc_leadlag 3d EWM smoothing + oi_momentum cli | 0.000000 |
| 0 | [v4-s17-5] CT dvol_fear normalization span 252->504 (2yr bas | 0.000000 |
| 0 | [v4-s17-6] CT funding_extreme normalization span 252->504 (2 | 0.000000 |
| 0 | [v4-s17-7] FC vrp normalization span 252->504 (2yr baseline; | 0.000000 |
| 0 | CT mvrv_fd: fractionally-differenced MVRV (d=0.4) replaces r | 0.000000 |
| 0 | FC VRP frac_diff (d=0.4): fractionally-differenced VRP achie | 0.000000 |
| 0 | FC funding_momentum EWM smoothing (span=3) before 28d diff:  | 0.000000 |
| 0 | CT mvrv_zscore percentile rank (252d): stationary bounded [0 | 0.000000 |
| 0 | TF vol_dispersion Parkinson vol window 21d->14d: horizon-mat | 0.000000 |
| 0 | TF tsmom_21d EWM smoothing (span=3): smoothed return before  | 0.000000 |
| 0 | TF oi_momentum EWM span 3->5: more smoothing of 14d OI pct_c | 0.000000 |
| 0 | TF oi_momentum EWM span 5->7: additional smoothing; TF IC +0 | 0.000000 |
| 0 | TF oi_momentum EWM span 7->10: TF IC +0.048->+0.049; composi | 0.000000 |
| 0 | [v4-s18-38] CT funding_divergence EWM smooth (span=3) before | 0.000000 |
| 0 | [v4-s18-42] FC funding_persistence EWM smooth (span=3) after | 0.000000 |
| 0 | [v4-s18-46] FC VRP frac_diff clip at +-5: FC IC +0.0001; avg | 0.000000 |
| 0 | [v4-s18-53] CT mvrv percentile rank 252d->126d: CT IC +0.079 | 0.000000 |
| 0 | [v4-s18-54] CT mvrv percentile rank 126d->84d: CT IC +0.083- | 0.000000 |
| 0 | [v4-s18-57] CT funding_extreme 14d->7d avg: CT IC +0.087->+0 | 0.000000 |
| 0 | [v4-s18-61] TF tsmom_21d EWM span 3->5: TF IC +0.049->+0.051 | 0.000000 |
| 0 | [v4-s18-64] FC funding_stability EWM (span=3) before 28d std | 0.000000 |
| 0 | [v4-s18-65] FC funding_stability EWM span 3->5 before std: F | 0.000000 |
| 0 | [v4-s18-66] FC funding_stability EWM span 5->7 before std: F | 0.000000 |
| 0 | [v4-s18-70] FC funding_momentum EWM (span=3) after 28d diff: | 0.000000 |
| 0 | [v4-s18-71] CT recession_momentum VIX EWM smooth (span=3) be | 0.000000 |
| 0 | [v4-s18-72] CT recession_momentum VIX EWM span 3->5: CT IC + | 0.000000 |
| 0 | [v4-s18-73] CT recession_momentum VIX EWM span 5->7: CT IC + | 0.000000 |
| 0 | [v4-s18-74] CT recession_momentum VIX EWM span 7->10: avg_co | 0.000000 |
| 0 | [v4-s18-77] CT recession_momentum DXY EWM (span=5) before 21 | 0.000000 |
| 0 | [v4-s18-79] CT DXY EWM span 5->7: CT IC +0.097->+0.099; comp | 0.000000 |
| 0 | [v4-s18-85] TF oi_momentum pre-smooth raw OI (span=3) before | 0.000000 |
| 0 | [10-asset-baseline] Universe expanded 5->10 assets (PHASE1_S | 0.000000 |
| 0 | [10-asset-baseline-corrected] No-Hurst baseline; Hurst=0.3 w | 0.000000 |

## TFS-Targeted Experiments

| Description | Status | Rationale |
|-------------|--------|-----------|
| TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more | discard | TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more momentum = more TFL |
| TFS-2 diff 7->14: TFS IC -0.009 (more noise in longer window | discard | TFS-2 diff 7->14: TFS IC -0.009 (more noise in longer window), composite -0.003 |
| TFS-3 asset-specific price-vs-63dMA: replaces market-wide br | keep | TFS-3 asset-specific price-vs-63dMA: replaces market-wide breadth, TFS IC -0.009 |
| TFS-2 pure funding momentum (remove level): TFS IC 0.048->0. | discard | TFS-2 pure funding momentum (remove level): TFS IC 0.048->0.043 (level was load- |
| TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037 | keep | TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037), TFS IC 0.048->0.0 |
| TFS-1 momentum reversal gating (pos->neg transition): TFS IC | keep | TFS-1 momentum reversal gating (pos->neg transition): TFS IC 0.015->0.048, avg_c |
| TFS-3 cross-under MA transition: TFS IC 0.048->0.019 (transi | discard | TFS-3 cross-under MA transition: TFS IC 0.048->0.019 (transition too restrictive |
| TFS-4 DXY remove crypto decline gate: TFS IC 0.048->0.063 bu | discard | TFS-4 DXY remove crypto decline gate: TFS IC 0.048->0.063 but avg_corr 0.087->0. |
| TFS autocorrelation trend-break: autocorr scaling conflicts  | discard | TFS autocorrelation trend-break: autocorr scaling conflicts with TFS-1 reversal  |
| TFS vol-dispersion: trend-follow benefits from asset-specifi | keep | TFS vol-dispersion: trend-follow benefits from asset-specific downtrend identifi |
| TFS DVOL regime scaling: DVOL elevated predicts both-directi | discard | TFS DVOL regime scaling: DVOL elevated predicts both-direction moves (not specif |
| v2 baseline: re-eval under book-specific IC horizons (tfl:7d | keep | v2 baseline: re-eval under book-specific IC horizons (tfl:7d tfs:3d ctl:7d cts:2 |
| TFS multi-confirm 4/4->3/4 full: TFS IC collapsed 0.066->0.0 | discard | TFS multi-confirm 4/4->3/4 full: TFS IC collapsed 0.066->0.011, avg_corr +0.030, |
| TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_ | discard | TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_corr +0.027 (signal  |
| TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984- | keep | Same mechanism as CTS modulation: suppress TFS when opposing other books net dir |
| TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV - | discard | TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV -6.7pp, portfolio_sco |
| TFS mean-reversion autocorrelation scaling: TFS IC +0.0002,  | keep | TFS mean-reversion autocorrelation scaling: TFS IC +0.0002, composite +0.00006 |
| TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031  | discard | TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap  |
| TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0. | discard | TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides O |
| Credit spread HY OAS as TFS scaler: zero effect, 520-wk perc | discard | Data coverage issue — needs BAMLH0A0HYM2 backfill to 2012 |
| Amihud illiquidity as TFS scaler: TFS IC -0.00006, 21d rolli | discard | Different timescale mismatch — Amihud monthly vs TFS 3d |
| TFS gate relaxation 4/4->3/4 full: TFS IC CRASHED 0.049->0.0 | discard | Gate relaxation requires high IC (CTS 0.116 yes, TFS 0.049 no) |
| [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDI | keep | v4 migration; veto gate FAILED (CT IC < 0 at 21d); composite -0.092 |

## Cross-references
- [[architecture/signal_books]]
- [[experiments/sessions/session_01]]
- [[experiments/sessions/session_02]]
- [[experiments/sessions/session_03]]
- [[experiments/sessions/session_04]]
- [[experiments/sessions/session_05]]
- [[experiments/sessions/session_06]]
- [[experiments/sessions/session_07]]