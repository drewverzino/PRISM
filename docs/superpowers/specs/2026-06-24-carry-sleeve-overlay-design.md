# PRISM Carry-Sleeve Overlay Design

**Date:** 2026-06-24
**Branch:** `feature/macro-sleeve-overlay` (carry work continues here; cut `feature/carry-sleeve-overlay` if isolation preferred)
**Approach:** Trade the existing FC (funding-carry) book standalone as a vol-matched risk sleeve, risk-parity–combine it with the PRISM-core return using the existing optimization-free `src/macro/combiner.py`, and measure whether the *failing* validation gates move. Gated by a cheap Phase-0 orthogonality kill-check.
**Spec reference:** `CLAUDE.md` §Portfolio/Validation; `docs/presentation/audit_interview_prep.md` (honest gate state).
**Prior design docs:**
- `docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md` — the macro overlay (NEGATIVE result; reused infrastructure).

---

## Problem

After the 2026-06-24 audit remediation (causal point-in-time universe curation + real costs), PRISM has a **real but marginal** edge: IS Sharpe 0.85 arith / 0.70 geo, CPCV 15/15 positive ✅, PBO 0.25 ✅ — but three gates **fail**:

| Gate | Value | Target | Status |
|------|-------|--------|--------|
| Bootstrap CI lower | 0.275 | > 0.40 | ❌ |
| DSR (at real `cpcv_std`=0.57) | p ≈ 1.0 | p < 0.05 | ❌ |
| WFCV-10 | 1/3 folds positive | 3/3 & mean > 0.5 | ❌ |

**All three fail for one reason: cross-regime return DISPERSION, not a low mean.** Bootstrap-lower and DSR are dispersion penalties; WFCV-10 fails because 2024 goes negative. So the objective is to **make the existing edge more consistent across regimes**, which raises Sharpe *and* moves all three gates — not to raise the headline mean (that path fails DSR harder).

### Where the dispersion comes from (measured, `/tmp/fork_diag.py`, current data)

Per-book pooled forward IC by year (combined_e2_bv26):

| Year | TF | CT | FC | Router perceives | IS Sharpe | WFCV-18 OOS |
|------|----|----|----|------------------|-----------|-------------|
| 2022 bear | −0.040 | **+0.099** | +0.004 | 99.6% chop | 1.20 | +1.12 |
| 2023 recovery | **+0.048** | −0.048 | +0.029 | 44%tr/55%ch | 0.78 | +1.30 |
| 2024 chop | −0.008 | **+0.151** | +0.023 | 73% chop | 1.02 | +0.60 |
| 2025 ETF | −0.068 | +0.045 | +0.013 | 83% chop | 0.68 | **+0.07** |
| **full** | **+0.013** | **+0.051** | **+0.025** | — | 0.85 | — |

Three findings drove this design (each ruled out a candidate lever):

1. **Routing is roughly right** — the router perceives chop in 2022/24/25 and grants CT top authority. The HMM is healthy on the daily path (probe: 2/91 stale refits, balanced occupancy — `scripts/diagnostic_hmm_health.py`). → *HMM robustness is not a Sharpe lever.*
2. **The directional edge is regime-bifurcated and self-cancelling** — TF (full IC 0.013 = noise) works only in clean trend; CT works in chop, negative in trend. This bifurcation IS the dispersion source. → *Can't be fixed without changing locked weights or optimizing.*
3. **FC (crypto funding/basis carry) is the only book positive every year** (+0.004 → +0.029). The one consistent dispersion-reducer — currently a minority contributor because its IC is small and the combiner routes by IC × φ. → *This is the lever.*

Conditional vol-management (Moreira–Muir) was considered and **rejected**: it reduces *exposure* in high-vol periods, but PRISM's weak folds (2024–25) are *low-signal chop*, not high-vol crashes (the strong fold, 2022, is the crash year). Vol-management would trim the good year and not lift the bad years. PRISM also already disables `RiskManager` (discrete vol-spike halving) because RM-on costs ~0.5 CPCV Sharpe.

## Goal

Add a consistent, orthogonal return stream that **lifts the weak 2024–25 chop folds**, compressing cross-regime dispersion so the failing gates move:

- **Primary success:** bootstrap CI lower bound rises toward/above 0.40; WFCV-10 improves to ≥ 2/3 positive with mean > 0.5; DSR p-value falls materially (full pass is a stretch — see Non-goals).
- **Do-no-harm:** PRISM-alone CPCV (15/15) and PBO (0.25) are not degraded; combined geo Sharpe ≥ PRISM-alone.
- **Honest negative is acceptable:** if Phase 0 shows crypto carry is too weak/correlated (like the macro sleeve), the experiment is killed and documented as a negative result.

## Non-goals

- **Not** raising the headline IS Sharpe as a target (raising the mean while dispersion stays high fails DSR).
- **Not** a full DSR pass guarantee — at `cpcv_std`=0.57 vs mean 0.85, DSR is a brutal gate; the realistic deliverable is bootstrap-lower + WFCV-10 movement and a materially better (if still borderline) DSR.
- **Not** any ML, mean-variance optimization, or swept parameters. The risk fraction, vol-match lookback, and carry signal are FIXED from first principles. (Echoes the IC-optimization program conclusion: optimization overfits this data; theory-grounded design wins.)
- **Not** changing the locked regime template weights or the FC book's internal feature weights.
- **Not** adding new external data sources (macro sleeve already showed external signals too weak).

## Architecture

Reuse the macro-overlay framework wholesale — it is sleeve-agnostic, causal, and optimization-free.

```
PRISM-core weekly return  ─┐
                           ├─►  combine_crypto_tilt(core, {"carry": sleeve},
crypto carry sleeve return ─┘        crypto_risk_frac=0.70)  ──►  combined return
                                                                       │
                                              before/after gate harness │
                                     (CPCV · bootstrap-CI · DSR · WFCV)  ▼
                                                              PRISM-alone vs PRISM+carry
```

### Components

**Reused unchanged (`src/macro/`):**
- `combiner.vol_match` — scale a return series to a common weekly-vol target (trailing, shifted; causal).
- `combiner.combine_crypto_tilt(crypto, macro_sleeves, target_weekly_vol, crypto_risk_frac, lookback)` — crypto (PRISM) gets `crypto_risk_frac` of the risk budget; the sleeve(s) split the rest. Optimization-free.
- The before/after validation pattern in `analysis/macro_overlay/run_macro_overlay.py`.

**New (`src/macro/carry_sleeve.py` — small, pure functions):**
- `build_carry_sleeve_returns(book_scores_fc, returns_panel, cost_bps, rebal="W-FRI") -> pd.Series`
  - Input: the FC book forecast panel (dates × assets, values in [−1,1]) and the daily log-return panel.
  - Cross-sectional position from the FC forecast (normalized so gross ≤ 1, dollar-tilt allowed since FC is symmetric carry), **lagged one period** (causal), marked to the next period's return, net of turnover cost `Σ|Δw|·c`. Weekly bucketed (Friday).
  - This is the cross-sectional analogue of the existing single-instrument `sleeves.build_sleeve_weekly_returns`.
- *(Robustness variant)* `build_xs_funding_carry_returns(funding_panel, returns_panel, cost_bps)` — pure canonical crypto carry: rank by trailing-14d funding, long lowest / short highest quantile, dollar-neutral.

**New (`analysis/carry_overlay/run_carry_overlay.py` — experiment driver):**
- Phase 0 kill-gate, then before/after gates, JSON + report out (mirrors `run_macro_overlay.py`).

### Data flow

1. Run `run_v4_pipeline` (combined_e2_bv26) → `PipelineResult.weekly_returns` (PRISM-core) and `PipelineResult.book_scores["fc"]` (FC forecast).
2. `build_carry_sleeve_returns(fc_scores, returns_panel, cost_bps)` → carry-sleeve weekly return.
3. **Phase 0:** standalone Sharpe of the sleeve + Pearson/Spearman corr(sleeve, core). Kill-check.
4. `combine_crypto_tilt(core, {"carry": sleeve}, target_weekly_vol, 0.70)` → combined return.
5. Run CPCV / bootstrap-CI / DSR / WFCV on **core alone** and **combined**; tabulate deltas.

## Phase 0 — orthogonality kill-gate (build first)

Cheapest possible check, before any combination work:

- Construct the carry-sleeve weekly return (steps 1–2 above).
- Compute: standalone annualized Sharpe; correlation to PRISM-core weekly return; the sleeve's own per-year Sharpe (must be positive in ≥3 of 4 years — it is the *consistency* we are buying).
- **KILL if** standalone Sharpe ≤ 0.20 **OR** |corr to core| > 0.50 **OR** the sleeve is negative in 2024 *and* 2025 (the folds we need to lift). Document the kill numbers; stop.
- **PROCEED only if** the sleeve clears all three — then the s·√k diversification benefit is real and worth combining.

## Parameter discipline (FIXED — not swept)

| Parameter | Value | Source / rationale |
|-----------|-------|--------------------|
| `crypto_risk_frac` | 0.70 | First-principles: PRISM is the primary book, carry a diversifying minority. Reported, not optimized. A single robustness point at 0.60 may be shown, never a sweep-to-max. |
| `vol_match` lookback | 63 trading days | Frozen from the macro-overlay spec (§6). |
| `target_weekly_vol` | PRISM-core's own trailing weekly vol | Matches the sleeve to the book it diversifies. |
| FC sleeve signal | existing FC book forecast (unchanged) | No new feature engineering; FC's IC is the measured edge. |
| `cost_bps` | per-asset from `config.COST_BPS` (40–60 bps alts) | Same honest cost table as the remediated pipeline. |

The carry IS the diversifier. Tuning the risk fraction to maximize combined Sharpe would be the exact overfit the IC-shrinkage and macro-sleeve results warn against.

## Validation plan

Reuse the before/after harness. Report a single table: **PRISM-alone vs PRISM+carry** on `{IS geo Sharpe, CPCV %pos & mean, PBO, bootstrap-CI lower, DSR p, WFCV-18 folds, WFCV-10 folds}`.

- **Accept** if: bootstrap-lower↑ (target > 0.40), WFCV-10 ≥ 2/3 positive with mean > 0.5, DSR p materially lower, and no degradation of CPCV/PBO or PRISM-alone Sharpe.
- **Validated OOS:** the WFCV folds re-combine per fold (sleeve + core both computed train-causally via the existing injection paths). The combination weights are fixed, so no per-fold fitting is introduced.
- **Reject / kill** at any point the deltas are flat or negative; record honestly (a second negative overlay result is still a publishable finding and strengthens the interview narrative).

## Risks & honest caveats

1. **PRISM already contains FC.** The sleeve re-expresses an existing signal at full risk weight, not brand-new alpha. The benefit is *sizing* carry as a fixed bucket vs. IC-diluted in the blend; Phase 0 measures whether the standalone sleeve is actually orthogonal to PRISM's TF/CT-dominated return. If corr ≈ 1, no benefit — killed in Phase 0.
2. **Crypto carry has its own crash tail** — extreme-negative funding clusters in stress; the sleeve may import a left tail that *worsens* dispersion. The before/after bootstrap-CI and WFCV catch this.
3. **Same architecture that just failed for macro.** The only difference is signal strength (crypto carry has measured per-year IC; external macro did not). Phase 0 is the explicit guard against repeating that failure unknowingly.
4. **FC options features are BTC/ETH-only** — for 16 of 18 assets FC relies on funding persistence/momentum/stability/relative-funding. The XS-carry robustness variant (funding-only) avoids the options dependence and is the cleaner cross-asset signal if the FC-book sleeve underperforms.

## Build sequence

1. **Phase 0 kill-gate** — `src/macro/carry_sleeve.build_carry_sleeve_returns` + `analysis/carry_overlay/run_carry_overlay.py` (Phase-0 section only). Construct sleeve, measure standalone Sharpe + corr + per-year consistency. **Decision point: kill or proceed.**
2. **Combination + before/after gates** — wire `combine_crypto_tilt`; run CPCV/bootstrap/DSR/WFCV core-vs-combined; produce the comparison table + JSON.
3. **Robustness variant (only if Phase 1–2 promising)** — pure XS funding-carry sleeve; re-run gates; compare to the FC-book sleeve.
4. **Document** — write the verdict (positive or negative) to `autoresearch/notes/` and update `CLAUDE.md`/wiki with the honest result.

Each phase is independently validated; tests (pytest) accompany the new pure functions (causality: position lag, turnover cost sign, NaN handling; bit-exact vol-match reuse).

## Acceptance criteria

- Phase 0 kill-gate implemented and run; decision recorded with numbers.
- If proceeding: a single before/after gate table on current data, OOS-validated, with an explicit accept/reject verdict against the targets above.
- No swept parameters; all knobs traceable to this spec's fixed-value table.
- New pure functions covered by unit tests; no regression in existing `src/macro/` or portfolio tests.
