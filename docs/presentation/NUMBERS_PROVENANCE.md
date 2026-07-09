# Numbers Provenance — PRISM Alpha Research Deck

> **⚠️ VINTAGE NOTE — 2026-07-09.** Rows marked `RE-RUN 2026-06` cite live file paths
> (notably `wfcv_18asset.json`) whose **contents have since changed twice**: the
> 2026-06-28 $1MM cost-basis refresh and the 2026-07-09 fold refresh. Treat those rows'
> values as the 2026-06-12 snapshot, not the current files. Current canonical: WFCV
> folds +0.92/+0.78/+0.85/+0.80/−0.17 (2026 YTD, 28 wk, through Jul 9), mean 0.64,
> 4/5 positive — `docs/presentation/data/wfcv_refresh_20260709.log` has the audit trail.

> **AUDITED 2026-06-11:** every deck claim was swept by an adversarial multi-agent audit
> (`AUDIT_REPORT.md`, `audit/claims_ledger.md`): 23 errors fixed, 9 convention differences
> labeled on-slide, 6 negligible items documented. The conventions table in AUDIT_REPORT.md
> is the single source of truth for log-vs-simple returns, daily-vs-weekly drawdowns, and
> documented-vs-reconstruction datasets.
>
> **DATA REFRESHED 2026-06-12 (evening):** all RE-RUN numbers regenerated on data through
> 2026-05-31 (330 weekly obs; was 2025-12-21/307) after a top-up backfill. Window extension was
> a one-line END-date change in `dump_results.py`/`dump_stats.py`; WFCV gained a partial-2026
> fold; benchmarks gained a strategy-aligned BTC block. Pre-2026 path values shifted slightly
> because the backfill re-upserted full CoinMetrics/Deribit history (upstream revisions) —
> the pipeline itself is deterministic (HMM restarts use fixed seeds 0..19).
>
> **RE-AUDITED 2026-06-12** (post-accessibility-rework): full number, claim, figure, narration,
> and visual-design sweep — see `AUDIT_REPORT_2026-06-12.md`. All headline numbers reconciled;
> fixes were typographic (figure hyphens/case, one clipped axis label), one benchmark-window
> wording (BTC ≈ 0.6, see row below), and stale internal references.

Every number that appears in `PRISM_alpha_research.pdf` (and the superseded `.pptx`), with its source.
Two provenance classes:

- **DOCUMENTED** — the canonical S32 research record, committed to this repo
  2026-04-12/13 (commits `b9ad60b`, `ca23ee5`). The original research machine
  (Windows, canonical `data/prism.db`) is no longer accessible; these numbers
  are the historical record and cannot be regenerated bit-exactly.
- **RE-RUN 2026-06** — recomputed on this Mac on an independently re-collected
  dataset (public APIs, June 2026). Used only as structural corroboration and
  for clearly-labeled "reconstruction" figures. Known data gaps vs canonical:
  options chain (snapshot-only fetcher — history unrecoverable), OI/liquidations/
  long-short before 2023-10 (Gate API depth), FRED macro + CoinGlass leverage
  (keys lost with machine), ADA/AVAX funding before 2025-10, Google Trends
  before 2021-06.

| Deck claim | Value | Class | Source |
|---|---|---|---|
| IS Sharpe (18 assets, causal IC) | 1.24 | DOCUMENTED | `CLAUDE.md` §Portfolio layer; `wiki/experiments/sessions/session_32_walk_forward_cv.md` |
| IS CAGR / MaxDD / Calmar | 24.3% / −8.0% / 2.43 | DOCUMENTED | same |
| CPCV | 15/15 positive, mean 1.24 | DOCUMENTED | `CLAUDE.md` |
| PBO | 0.375 (fails 0.30 gate, passes 0.50) | DOCUMENTED | `CLAUDE.md`; structural diagnosis in S31 morning report |
| DSR | p = 0.016 at n = 200 trials | DOCUMENTED | `CLAUDE.md` §dsr.py |
| Bootstrap weekly CI | [0.50, 1.95] | DOCUMENTED | `CLAUDE.md` |
| WFCV 10-asset folds | +0.90 / +1.60 / +1.01 (mean 1.17, agg 1.14, 159 OOS wk obs) | DOCUMENTED | `autoresearch/notes/morning_report_s32.md` |
| Per-fold alpha/beta/capture (documented 10-asset) | α +17.2/+21.8/+4.6% vs BTC; β ∈ [−0.03, +0.05] vs BTC; up-capture <16%, down ≤0 | DOCUMENTED | `autoresearch/notes/session32_results/run_output_causal.txt` — RETAINED AS RECORD; slide 14 now shows the 18-asset reconstruction 5-fold character instead (row below) |
| Character chart (slide 14, 18-asset reconstruction, 5 folds) | Jensen α vs BTC +18/+60/+19/+12/+16% (2022–26); BTC β −0.07/−0.14/+0.04/−0.05/+0.02 (all |β|≤0.15); SPY β −0.03/+0.11/+0.16/−0.02/**+0.48** (2026 = 24-wk partial, flagged on-slide); up-capture ≤11%, down-capture <0 every fold | RE-RUN 2026-06 | `docs/presentation/data/wfcv_18asset.json` folds `btc_active_metrics`/`spy_active_metrics` (`f09_alpha_character.py`) |
| WFCV 18-asset stored | 2023: 1.045, 2024: 1.323 (agg 1.124) | DOCUMENTED | `autoresearch/notes/session32_results/walk_forward_results.json` |
| Leak: 1.68 → 1.04 (−38% haircut) | 1.6816 / 1.0441 | DOCUMENTED | `autoresearch/notes/morning_report_s32.md` |
| Leak PBO shift 0.375 → 0.500 | — | DOCUMENTED | same |
| Universe sweep 10→25 assets | 1.04 / 0.25 / 1.03 / **1.24** / 0.79 / 0.54 | DOCUMENTED | `wiki/experiments/sessions/session_32_walk_forward_cv.md` |
| Fundamental Law | IC ≈ 0.065, ceiling ≈ 1.48, ~70% of ceiling | DOCUMENTED | `autoresearch/notes/morning_report_s32.md` |
| Scalar matrix values | TF 1.2/0.5/0.3 · CT 0.6/1.1/1.2 · FC 0.9/1.0/0.8 | DOCUMENTED | `src/regime/templates.py::SCALAR_MATRIX` |
| Feature tables (28 features, IC horizons, windows) | — | DOCUMENTED | `wiki/architecture/signal_books.md` |
| Cost model | BTC/ETH 10bps, SOL/AVAX 25bps, LINK 40bps RT, 20bps fallback + short-leg funding | DOCUMENTED | `src/portfolio/costs.py::DEFAULT_COST_BPS` |
| BTC 2022 return | −64.7% | DOCUMENTED | `autoresearch/notes/morning_report_s32.md` |
| 32 sessions / 183 experiments / 77 keeps (42%) | — | DOCUMENTED | `wiki/experiments/sessions/` (32 files); `autoresearch/results.tsv` |
| 956 unit tests green at S32 | — | DOCUMENTED | `autoresearch/notes/morning_report_s32.md` preflight |
| Leak corroboration | 2.00 leaked vs 1.37 causal (−32% haircut; through 2026-05) | RE-RUN 2026-06 | `docs/presentation/data/leak_ablation.json` (`scripts/presentation/dump_results.py`) |
| CPCV corroboration | 15/15 positive | RE-RUN 2026-06 | `docs/presentation/data/validation_gates.json` |
| PBO corroboration | 0.25 on the refreshed window (was 0.500 on the →2025-12 window) — passes even the strict 0.30 bar; the deck keeps the documented 0.375 FAIL as primary | RE-RUN 2026-06 | same |
| Bootstrap CI corroboration | [0.68, 2.08] (validation run) / [0.66, 2.08] (f10 seed-42 recompute — Δ = seed noise) | RE-RUN 2026-06 | same |
| WFCV 2026-06 (18 assets, 5 folds incl. 2025 + partial 2026) | +1.61 / +2.04 / +1.50 / +1.19 / +1.51 (2026 YTD, 24 wk obs, PARTIAL) — all positive | RE-RUN 2026-06 | `docs/presentation/data/wfcv_18asset.json` |
| Headline refreshed band (slide 12) | refreshed through May 2026: Sharpe 1.37, CAGR 33%, MaxDD −19% (330 wk) — shown as a band beneath the sealed documented heroes (1.24/24.3%/−8.0%, unchanged) | RE-RUN 2026-06 | `is_backtest.json::metrics` |
| WFCV replication CAGR row (slide 13) | +32/+61/+29/+18/+21% (2022→2026 YTD) | RE-RUN 2026-06 | `wfcv_18asset.json` folds `oos_cagr` |
| Reconstruction equity curve (A2) | Sharpe 1.37, CAGR 33.2%, MaxDD −18.7% (daily), n=330, 2020-02-09→2026-05-31 | RE-RUN 2026-06 | `docs/presentation/data/is_backtest.json` — labeled NOT canonical |
| Cost sensitivity sweep (slide 11) | see `cost_sensitivity.json` | RE-RUN 2026-06 | `docs/presentation/data/cost_sensitivity.json` — labeled structure-not-levels |
| Exposure/leverage figure (A4) | gross leverage + net exposure 2020–2026, 2× cap shown | RE-RUN 2026-06 | `figures/f11_exposure.png` from the reconstruction backtest weights (`dump_results.py`); labeled on-slide "reconstruction series, same data caveats as A2" |
| Annual turnover | ~2900%/yr on the reconstruction — EXCEEDS the project's own 500% red-flag range; attributed to data-gap-driven signal instability + daily CUSUM cadence (~59 rebal/yr). NOT shown in the deck; canonical turnover was never recorded in repo docs. | RE-RUN 2026-06 | `is_backtest.json::annual_turnover` |
| Dashboard screenshot | live capture 2026-06-10 | RE-RUN 2026-06 | `figures/dashboard_live.png`; forward test relaunched this session (fresh `data/paper_trade.db`, first rebalance logged 2026-06-05) |
| Tier-1 time-series IC (canonical method) | TF +0.055 (t 3.5) / CT +0.079 (t 6.1) / FC +0.010 (t 0.6, not significant on extended window) — vs documented +0.052 / +0.099 / +0.043; FC degradation reflects options/funding-history gaps + 2026 H1 | RE-RUN 2026-06 | `data/stats_suite.json::tier1_ts_ic` (`dump_stats.py`); method replicates `autoresearch/evaluate.py::_compute_book_ic` at horizons 14/21/7d; shortfalls align with unrecoverable features (options chain, ADA/AVAX funding) |
| Cross-sectional IC + NW t-stats | CT +0.029 (t_NW 5.0 @21d), FC +0.021 (t_NW 3.4 @21d), TF ~0/negative @14d (TS engine, not XS ranker) | RE-RUN 2026-06 | `stats_suite.json::cross_sectional_ic` |
| Forecast monotonicity | Q5−Q1 = +0.72%/7d, t_NW +2.50, n=2,380 days | RE-RUN 2026-06 | `stats_suite.json::monotonicity` |
| Portfolio t-stats | Sharpe 1.37 (t_NW +3.81) · PSR>0 99.97%, PSR>1.0 81.9% · VaR95 −3.3% / CVaR95 −5.7% wk | RE-RUN 2026-06 | `stats_suite.json::portfolio` |
| CAPM (HAC, 4 lags) | vs BTC: α +22.3%/yr (t +3.09), β +0.054, R² 0.022 · vs SPY: α +23.4%/yr (t +3.18), β +0.048, R² 0.002 | RE-RUN 2026-06 | same |
| Distribution | skew +0.11, excess kurtosis +2.48, hit 58.8% (below the 60% line on the extended window; the 307-week series read 60.9% and was flagged — both reads disclosed on slide 15) | RE-RUN 2026-06 | same; documented hits in `run_output_causal.txt` |
| DSR sensitivity (n=200) | PASS at σ(SR)=0.3 (p<0.001); FAIL at σ(SR)≥0.5 — replicates the adversarial methodology of `wiki/analysis/statistical_rigor.md` on the causal pipeline | RE-RUN 2026-06 | `stats_suite.json::portfolio.dsr_sensitivity` |
| Golden-test n_weeks "drift" | RESOLVED: not a data gap — the golden fixture's IS window floats with data extent (80% of BTC history); incomparable across DBs by design | — | `tests/test_portfolio/test_pipeline_v4.py::is_window_fs` |
| FRED series | recession_prob (88 mo), tips_10y (1,860 d) recovered keyless via fredgraph.csv (source='fredgraph') | RE-RUN 2026-06 | one-off ingest, 2026-06-10 |
| PM blends (slide 18) | 10% PRISM sleeve: 60/40 Sharpe 0.79→1.04 (DD −21%→−19%); BTC book 0.84→0.89; 20%: 1.28 / 0.95; 30%: 1.47 / 1.03 | RE-RUN 2026-06 | `data/pm_analysis.json` (`dump_pm_analysis.py`); 306 aligned W-SUN weeks, weekly-rebalanced, SPY/AGG via yfinance, Sharpe=mean/std·√52 no rf |
| Tail behavior (slide 18) | same six BTC worst weeks; PRISM median −1.6%, worst −4.2%, mean +0.2% (carried by one +9.6% week — slide discloses this). Path values moved vs the 06-10 run due to upstream history revisions (CoinMetrics/Deribit re-upserts) | RE-RUN 2026-06 | same |
| Adversarial verification (2026-06-10) | 3-agent workflow: independent recomputation of all PM-slide numbers PASSED (within 0.006 Sharpe; BTC-side/tails/correlations exact). PM-critique findings incorporated: reconstruction-vs-documented Sharpe gap now disclosed on slide 18; tail claim reframed to median; sleeve framing scoped to risk-budget arithmetic; PBO fail + holdout disclosures live on slides 17/18 (the PM-underwriting slide was cut in the 2026-06-12 accessibility rework). Known caveat: blends use 306 of 307 alignable weeks (the dropped first week slightly UNDERSTATES the uplift). | — | workflow wv846z22x transcript |
| Correlations (slide 18) | PRISM-BTC +0.16 (0.155 artifact, rounded half-up = conservative), PRISM-SPY +0.05, PRISM-AGG −0.02 (weekly, full sample) | RE-RUN 2026-06 | same |
| Veto triggers (PM-underwriting slide cut 2026-06-12; −25% kill switch remains on slides 10/19) | DD −15% warn / −25% kill, 13w rolling Sharpe < 0 watch, weekly loss < −11.74% (ES99) alert | DOCUMENTED | `config/paper_trading_config.yaml` (live platform config) |
| Book signal correlation (slide 3) | avg pairwise correlation ≈ 0.10 between TF/CT/FC signal panels | DOCUMENTED | `autoresearch/notes/v5_baselines.md` (avg_pairwise_corr 0.0957, S23 signal state) |
| HMM state semantics (slide 8) | trending = low-vol directional (high ADX); choppy = moderate-vol mean-reverting; stress = vol spike, macro fear, liquidation risk; states sorted by emission variance | DOCUMENTED | `src/regime/templates.py` lines 29–31 + CLAUDE.md §Regime layer |
| Stress trading tempo (slide 8) | CUSUM rebalance threshold 0.06 (trending/choppy) → 0.08 (stress) | DOCUMENTED | `run_v4_pipeline` default `regime_conditional_cusum` (S30 Track 1, CLAUDE.md) |
| "≈ 250 weekly observations" (slide 12) | The documented IS backtest ran on the first ~80% of the canonical record (last 20% sealed as holdout); 0.8 × ~310 weeks ≈ 250 | DOCUMENTED | holdout discipline in `CLAUDE.md`; golden-test note above (IS window = 80% of data extent) |
| BTC B&H Sharpe 0.59 — window/anchor caveat (slide 12) | The 0.59 artifact is log-weekly on the FULL re-collected history (W-FRI, 2019-11-01→2026-01-02, 323 wk). Aligned to the strategy's exact 307 weeks (2020-02-09→2025-12-21): 0.61 (W-FRI) / 0.64 (W-SUN, the strategy's own anchor). Slide 12 + narration now say "≈ 0.6 (0.59–0.64 depending on exact window alignment)" — the prior phrasing quoted 0.59 as "over the same years," which understated the benchmark by ~0.05 (direction favored PRISM; conclusion unchanged at any value in the range) | RE-RUN 2026-06 | `benchmarks.json::btc_metrics` + aligned recompute, audit 2026-06-12 |
| Bootstrap CI [0.73, 2.13] (A3 figure) vs [0.74, 2.12] (validation_gates.json) | Same method (fixed-block, 6-week blocks, 10,000 reps) on the same 307 weekly returns; the figure recomputes at render time with seed 42, the gates artifact came from a separate run. Δ = 0.01 on both bounds = bootstrap sampling noise — NEGLIGIBLE. Slide A3 text matches the figure it captions | RE-RUN 2026-06 | `scripts/presentation/f10_bootstrap.py` (SEED=42) vs `validation_gates.json::bootstrap`; audit 2026-06-12 |

## Bugs found and fixed during this rebuild (on master)

1. `pipeline_v4.py` daily mode: `ic_weights_override` was discarded and crashed
   (indentation regression from the post-S32 perf refactor; zero test coverage
   on that path). Fixed — call moved inside the `else` branch.
2. `pipeline_v4.py` both modes: `cost_bps_overrides` was accepted but never
   used (all call sites hardcoded `DEFAULT_COST_BPS`). Fixed — overrides merged
   over defaults; no-op when not provided.
3. `src/data/fetchers/gate.py`: contract-stats pagination assumed descending
   page order; Gate returns ascending pages at large limits, so incremental
   updates silently fetched nothing. Fixed — order-independent filtering.
4. `src/config.py`: yfinance ticker for UNI was `UNI-USD`, which is NOT
   Uniswap (its history predates Uniswap's Sep-2020 launch) and is now
   delisted. Fixed to `UNI7083-USD`; bogus UNI rows purged and refetched.

## Honest-claims checklist (Rule 3/4 pass)

- No naked Sharpe anywhere: every metric carries period, n, IS/OOS, costs flag.
- The IS path is explicitly devalued in narration ("a single in-sample path
  means little"); WFCV is presented as the honest estimate.
- PBO is shown as a FAIL on the scorecard, with its diagnosis.
- The holdout is described as sealed/untouched — and it still is.
- Reconstruction figures are labeled as such on the slide, not just here.
- Forward test claims: relaunched June 2026 fresh (Jan–Apr 2026 history lost
  with the original machine) — the deck says "relaunched," not "running since
  January."
