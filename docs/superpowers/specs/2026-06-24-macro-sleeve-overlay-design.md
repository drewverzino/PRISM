# Macro-Sleeve Diversification Overlay for PRISM — Design Spec (Pre-Registered)

**Date:** 2026-06-24
**Branch:** `feature/macro-sleeve-overlay`
**Status:** Pre-registration — all parameters frozen BEFORE any backtest numbers are observed.
**Author:** Drew Verzino (with Claude)

---

## 1. Goal & mechanism

PRISM's honest current state (post-remediation, current Mac data, `combined_e2_bv26`, n≈330 weekly):
IS Sharpe ~0.85 arith / 0.70 geo, CAGR 20.5%, MaxDD −20.6%. CPCV 15/15 positive ✅, PBO 0.25 ✅,
but **bootstrap CI lower 0.275 ❌ (<0.4)** and **DSR p≈1.0 ❌**. The edge is real but marginal.

The two failing gates are **dispersion** failures, not mean failures:
- DSR fails because `cpcv_std = 0.571` is large relative to the mean CPCV Sharpe (~1.36).
- Bootstrap lower fails for the same reason — a fat left tail on the Sharpe distribution.

**Mechanism of this change:** add return streams that are ~uncorrelated with crypto. By the
Fundamental Law of Active Management (IR ≈ IC·√breadth), genuine breadth comes from *uncorrelated
bets*, not more crypto alts (which are ~0.8 correlated → no breadth, only dilution). Combining
uncorrelated sleeves shrinks the CPCV path dispersion (`cpcv_std` ↓ → DSR can pass) and lifts the
Sharpe distribution's left tail (bootstrap lower ↑). This attacks exactly what is broken.

This is the only lever the `feature/regime-ic-optimization` program left open: its WS0–WS4 conclusion
was *"future gains must come from genuinely new data or signals, not from optimizing the existing
combination."* Re-optimizing crypto (ML on weights, more HMM states, sizing optimization, IC-based
feature selection) was tested OOS on this data and **loses**. This spec does NOT touch any of that.

## 2. Scope & non-goals

**In scope:** four macro return-stream sleeves (equities, gold, commodities, dollar) built from
literature-fixed trend + (where clean) carry signals, combined with the existing PRISM crypto return
stream via optimization-free risk parity, then measured against PRISM's existing validation gates.

**Non-goals (explicitly excluded):**
- No change to the crypto pipeline (`pipeline_v4.py`, books, regime, combiner, constructor). It stays
  bit-exact; golden regression tests remain valid.
- No optimization anywhere — no learned weights, no parameter sweeps, no mean-variance optimization.
  All params are pinned from published literature and frozen in §5–§7 below.
- No rates/treasury *sleeve* (user-restricted universe). Treasury yields are used only as a *signal
  input* to equity carry, never as a traded instrument.
- Not a live-execution design. Scope is paper/research: ETF sleeves are not tradeable on Coinbase/
  Kraken. Real-broker execution is deferred and out of scope.

## 3. Sleeve definitions

| Sleeve | Instrument (ETF) | Books | Rationale |
|---|---|---|---|
| Equity | SPY | TF + Carry | Broad US equity beta; the one sleeve with clean carry |
| Gold | GLD | TF | Safe-haven; diversifies crypto risk-off better than equities; no yield → no carry |
| Commodities | DBC | TF | Broad commodity (diversified, not single-name oil); carry needs futures curve we lack → TF only |
| Dollar | UUP | TF | USD index; macro risk-off hedge; foreign-rate data unavailable → TF only |
| Crypto | (existing PRISM weekly net return) | unchanged | The current strategy, treated as one sleeve |

Single liquid ETF per sleeve for the MVP. Adding instruments per sleeve (e.g., EFA/EEM for equity,
SLV for metals) is a documented future extension, not part of this pre-registration.

## 4. Data

- **Vendor:** **yfinance** (already a Core-v1 required dependency of the repo, keyless). AlphaVantage's
  MCP was used only to *verify* data availability on 2026-06-24 (`TIME_SERIES_DAILY` returns clean
  daily SPY OHLCV, 20+ yr); ingestion uses yfinance so the Python backtest needs no API key and the
  experiment is fully reproducible. This changes only the data vendor, not any frozen param.
- **Series:** SPY/GLD/DBC/UUP daily adjusted close (`yf.download(auto_adjust=True)` — total return,
  dividends reinvested); SPY dividend amounts (`yf.Ticker("SPY").dividends`) for the carry yield;
  `^IRX` (13-week T-bill yield, /100) for the carry T-bill leg.
- **Fetcher:** new `src/data/fetchers/macro.py`. Results cached locally to `data/macro/*.parquet`
  to avoid repeated yfinance calls (CLAUDE.md data-handling rule). Document provenance + fetch date.
- **Clock:** macro daily bars resampled to the **weekly Friday clock** PRISM already uses — this is
  the natural reconciliation point between the 252-day equity calendar and the 365-day crypto calendar.
  Weekly returns computed Friday-close to Friday-close; macro series forward-filled across crypto-only
  weekend days is NOT needed because we sample at the common weekly Friday timestamp.

## 5. Signal specifications — FROZEN (no tuning)

### 5.1 TF (all four sleeves)
Hurst-Ooi-Pedersen *A Century of Evidence on Trend-Following* multi-horizon blend.

For instrument with daily close `C_t`:
- Lookbacks `L ∈ {21, 63, 252}` trading days (≈ 1, 3, 12 months).
- For each `L`: `r_L = C_t / C_{t−L} − 1`; `sgn_L = sign(r_L) ∈ {−1, +1}` (0 if exactly flat).
- `TF_signal_t = mean(sgn_L) ∈ {−1, −1/3, +1/3, +1}`.

Signal is set using data through bar `t`; the position it implies is applied to the **next** period's
return (causal, `.shift(1)` on the signal before multiplying by forward return).

### 5.2 Carry (SPY only)
Equity risk-premium carry (Koijen-Moskowitz-Pedersen-Vrugt *Carry* 2018, equity case):
- `div_yield_ttm_t` = (sum of SPY dividends over trailing 252 trading days) / `C_t`.
- `tbill_t` = 3-month Treasury yield (`TREASURY_YIELD`, decimalized).
- `carry_raw_t = div_yield_ttm_t − tbill_t`.
- `carry_z_t` = z-score of `carry_raw` over a trailing 104-week window (causal), then
  `carry_signal_t = tanh(carry_z_t) ∈ (−1, +1)` — matching PRISM's `z → tanh` normalization.

### 5.3 Per-sleeve combined signal
- Equity: `signal_t = 0.5 · TF_signal_t + 0.5 · carry_signal_t ∈ [−1, +1]`.
- Gold / Commodities / Dollar: `signal_t = TF_signal_t`.

Equal 50/50 TF/Carry weight is fixed (no IC weighting, no optimization). Momentum and carry/value
are historically negatively correlated (Asness-Moskowitz-Pedersen 2013), so the equal blend is the
robust default, not a tuned choice.

## 6. Combination layer — optimization-free risk parity

Per sleeve `s`, raw weekly strategy return:
`R_s,t = signal_{s,t−1} · instrument_return_{s, t−1→t} − cost_{s,t}`  (crypto sleeve = PRISM net weekly return).

Vol-match each sleeve to a common target and equal-weight (equal risk budget):
- `σ_s,t` = trailing 63-week realized vol of `R_s` (causal, shifted by 1).
- `R̃_s,t = R_s,t · (v_target / σ_s,t−1)`, with `v_target = 0.10/√52` weekly (arbitrary; Sharpe is
  scale-invariant, so the choice is cosmetic).
- `R_combined,t = (1/N) · Σ_s R̃_s,t`,  `N = 5`.
- Final cosmetic rescale of `R_combined` to 15% annualized vol for apples-to-apples comparison vs
  PRISM-alone-at-15%.

**No mean-variance optimization** (error-maximization on estimated crypto covariances — Michaud).
Equal risk budget is the honest default.

**Robustness reports (labeled, NOT used to pick the headline):** also report (a) inverse-vol weights
across sleeves and (b) a crypto-overweight split (e.g., crypto 50% risk / macro 50%). These are
sensitivity checks, not optimization targets.

## 7. Cost model — FROZEN
Round-trip transaction cost in bps, charged on turnover `|Δsignal_s,t| · cost_bps,s`:
SPY 5, GLD 5, UUP 5, DBC 10. Conservative for liquid ETFs at weekly turnover. Net-of-cost only.
Crypto sleeve already carries PRISM's internal costs (config.COST_BPS / funding).

## 8. Validation plan — the deliverable

All over the crypto window **2019-11 → 2026-06, weekly**. Report **combined vs PRISM-alone**:

| Metric | Source module | Pass / question |
|---|---|---|
| Sharpe arith + geo, CAGR, MaxDD, Calmar | `benchmarks.py` | higher Sharpe at equal 15% vol? |
| CPCV (15 paths) mean + **std** | `validation/cpcv.py` | does `cpcv_std` shrink below 0.571? |
| Bootstrap CI lower | `validation/bootstrap_ci.py` | clears **0.4**? |
| DSR (sharpe_std = cpcv_std) | `validation/dsr.py` | **passes**? |
| WFCV folds (2022–2025) | `validation/walk_forward.py` | all folds positive, mean > 0.5? |

The hypothesis under test: cross-sleeve diversification shrinks `cpcv_std` and lifts the bootstrap
lower bound past 0.4 and DSR past threshold. The validation modules currently consume PRISM's internal
structures; the harness feeds the combined **weekly return series** into the same metric functions.
Where a module cannot cleanly accept an external return series, the harness replicates the exact
computation and documents the deviation (no silent reimplementation).

**DSR trial-count discipline:** this adds exactly ONE new pre-registered configuration (params frozen
above, no sweep). The harness records `trials += 1` for honest DSR deflation. If any parameter is
later swept, that is a NEW trial and must be logged.

## 9. Architecture / file layout

```
src/data/fetchers/alphavantage.py   # new: TIME_SERIES_DAILY, _ADJUSTED, TREASURY_YIELD; cached
src/macro/__init__.py
src/macro/sleeves.py                 # TF (1/3/12 blend) + equity carry signal computation
src/macro/combiner.py                # vol-match + equal-risk combination of sleeves + crypto
analysis/macro_overlay/run_macro_overlay.py   # harness: pull PRISM stream, build+combine, run gates,
                                              # print before/after table
tests/test_macro_sleeves.py          # signal correctness, causality (no-lookahead), cost accounting
```

The crypto pipeline is untouched. The harness obtains PRISM's weekly net return series from the
existing `run_v4_pipeline` output (exact extraction point confirmed at build time).

## 10. Honest expectations & risks (Rule 2 — not overselling)

- **Magnitude is empirical.** Standalone macro-trend Sharpe is modest (~0.3–0.5) and crowded. The win
  is the *combination*, not any single sleeve. This may *narrow* the gates without fully clearing DSR.
  A result that only narrows them is still honest and informative.
- **Correlation rises in risk-off.** Crypto–equity correlation spikes exactly in the stress regime
  where PRISM's edge concentrates, so the equity sleeve diversifies least when needed most. Gold,
  dollar (and the excluded rates) diversify stress better — a known limitation of this universe.
- **Short common window.** The combined test is bounded by the crypto window (~330 weekly obs); the
  significance question does not vanish just because we added sleeves.
- **Lookahead surface to guard (Rule 5):** signal `.shift(1)` before forward return; vol estimates
  trailing/shifted; carry z-score window causal; no full-sample scaling. Tests enforce causality.
- **Data caveat (Rule 10):** AlphaVantage field names/history depth verified only for SPY daily so far;
  GLD/DBC/UUP full history + `TIME_SERIES_DAILY_ADJUSTED` dividends + `TREASURY_YIELD` depth confirmed
  at build before relying on them.

## 11. Pre-registration statement

The following are FROZEN as of 2026-06-24, before any combined backtest number is observed:
instruments {SPY, GLD, DBC, UUP}; TF lookbacks {21, 63, 252}; equity carry = div_yield_ttm − 3m
T-bill, 104-week causal z, tanh; per-sleeve blend equity 50/50 TF/Carry, others TF-only; combination
equal risk budget over 5 vol-matched sleeves (63-week vol); costs {SPY 5, GLD 5, UUP 5, DBC 10} bps;
window 2019-11 → 2026-06 weekly. Headline = equal-risk; inverse-vol and crypto-tilt are labeled
robustness, not selection. Trial count increments by 1.
