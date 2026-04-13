# Autoresearch Session 31 — PBO Cracking

**Type:** experiments / validation diagnostics   **Updated:** 2026-04-12
**Branch:** `feat/v4-architecture` @ commits `b37d245`, `fa94db8`, `5e43dd0`, `5471b12`
**Tags:** #session #autoresearch #session31 #pbo #risk-manager #hhi #fc-ablation #cpcv-decomposition

## Summary

**Targeted PBO cracking session.** Followed the S31 plan at
`autoresearch/prompts/session31_pbo_cracking.md`. Four tracks of experiments
testing whether PBO < 0.30 is achievable via RM parameter softening (Track 1),
FC book ablation (Track 2), per-book CPCV diagnostics (Track 3), or HHI
concentration penalty (Track 4).

**Primary session goal (PBO < 0.30 while CPCV mean > 1.40): NOT MET.**
PBO=0.375 is a hard floor for the combined_e2_bv26 configuration. Root cause
identified: the IS/OOS rank instability is structural (2020-2021 bull sub-periods
dominate IS ranks and collapse OOS in 2022 bear), not attributable to any
single parameter or book.

**combined_e2_bv26 remains the v5 default.** No configuration found that strictly
improves on it. Infrastructure changes (stop_loss_sigma kwarg, hhi_penalty_weight
kwarg) are committed as backward-compatible no-ops.

## Infrastructure changes

| Change | File | Default | Notes |
|--------|------|---------|-------|
| `stop_loss_sigma` kwarg | `pipeline_v4.py`, `risk.py` | 3.0 (bit-exact) | Exposes per-position cumulative stop threshold |
| `hhi_penalty_weight` kwarg | `constructor.py`, `pipeline_v4.py` | 0.0 (no-op) | HHI concentration penalty on gross notional |

Two new test classes: `TestStopLossSigmaPlumbing` (2 tests), `TestHHIPenalty` (3 tests).

## Tracks

| Track | Scope | Experiments | PBO improvement? | Verdict |
|-------|-------|-------------|-----------------|---------|
| 1 | Marginal RM sweep: dd_full_exit, dd_floor, stop_loss_sigma, dd_exponent | 16 | No (locked 0.375 or worsens to 0.500) | FAIL |
| 2 | FC book ablation (zero FC weight, RM on/off) | 4 | No (2-book gives identical PBO=0.375) | FC not culprit |
| 3 | Per-book standalone CPCV decomposition | 3 | N/A (diagnostic) | All books independently PBO=0.375 |
| 4 | HHI concentration penalty sweep {0.0, 0.1, 0.2, 0.3} | 4 | No (0.1=unchanged; 0.2-0.3 worsen) | FAIL |

## Key findings

### Finding 1 — PBO=0.375 is a structural floor

All 27 S31 experiments fail the PBO < 0.30 gate. The CPCV path Sharpe distribution
has a persistent top-6 set (2020-2021 bull sub-periods) that generates high IS Sharpes
for ANY configuration. These sub-periods collapse OOS in 2022, creating a systematic
IS→OOS rank inversion. Portfolio-layer parameter changes cannot alter which calendar
months are 2020-2021.

### Finding 2 — dd_floor is a degenerate parameter (Sweep B)

All 4 `dd_floor` values (0.10, 0.15, 0.20, 0.25) produce bit-exact identical results
on combined_e2_bv26. The portfolio drawdown never reaches the floor rescaling path with
bv=0.26 + regime-conditional CUSUM. **Do not re-sweep dd_floor on this config.**

### Finding 3 — Softening stop_loss_sigma WORSENS PBO (Sweep C)

σ=3.0 → PBO=0.375. σ=4.0/5.0/999.0 → PBO=0.500. Counterintuitive: aggressive
stops produce better (lower) PBO than soft stops. The aggressive stop caps bull-market
gains and homogenizes path Sharpe distributions; soft stops allow bull paths to
outperform more freely, restoring the structural rank inversion.

σ=5.0 and σ=999.0 pass DSR at n=140 (p=0.040, p=0.000148) but fail PBO (0.500).
There is no RM configuration that simultaneously passes both gates.

### Finding 4 — FC is not the problem (Track 2)

Zeroing the FC book (2-book TF+CT) produces identical PBO=0.375 as the 3-book
combined. FC ablation drops IS Sharpe from 1.682 to 1.007 with no PBO benefit.

### Finding 5 — CT is the weakest standalone book (Track 3)

Standalone per-book CPCV:
- TF standalone: IS=1.327, CPCV mean=1.322, std=0.617, PBO=0.375, 15/15 positive
- CT standalone: IS=0.248, CPCV mean=0.295, std=0.986, PBO=0.375, 8/15 positive
- FC standalone: IS=0.966, CPCV mean=0.991, std=0.471, PBO=0.375, 15/15 positive

CT has the highest CPCV std (0.986) and lowest positive rate (53%). Its OOS path
Sharpes range from -1.46 to +1.96. However, since all three books independently
produce PBO=0.375, CT triage alone would not resolve the validation failure at the
portfolio layer.

### Finding 6 — HHI penalty does not disrupt rank ordering (Track 4)

| Config | IS Sharpe | CPCV mean | PBO |
|--------|-----------|-----------|-----|
| hhi=0.0 | 1.6816 | 1.7551 | 0.375 ❌ |
| hhi=0.1 | 1.6782 | 1.7517 | 0.375 ❌ |
| hhi=0.2 | 1.6563 | 1.7267 | 0.500 ❌ |
| hhi=0.3 | 1.6524 | 1.7230 | 0.500 ❌ |

HHI penalty scales gross leverage but does not change which sub-periods are most
advantaged IS (the rank ordering depends on regime composition, not leverage level).

## DSR trial count

S31 adds ~27 primary experiments. Combined S30+S31 total ≈ 267 trials. At n=267,
DSR expected_max_sharpe ≈ 1.74; combined_e2_bv26 IS=1.682 still passes at n≤200
(p=0.016) but fails at n=500 (p=0.184). Trial count budget is becoming binding.

## S32 recommendations (priority order)

1. **CT book signal triage** — Diagnose which CT signals drive the high CPCV std.
   Test tighter activation gate (3/4 instead of 2/4). Goal: reduce CT standalone
   std below 0.6. If CT can be stabilized, combined PBO may naturally improve.

2. **BOCPD-partitioned CV** — Replace uniform-time CSCV with regime-boundary-aware
   cross-validation. Within-regime PBO < 0.30 is a more meaningful criterion for a
   regime-conditional strategy than cross-regime PBO.

3. **New signal families** — OI momentum, options skew (Laevitas), macro regime
   signals (DXY, TIPS). Reduce bull-market dependency in the signal layer.

4. **Accept PBO=0.375 with annotation** — If S32 Priority 1-3 fail: the standard
   PBO threshold is 0.50 (López de Prado 2018). PRISM uses 0.30 as a conservative
   threshold. The gap between 0.375 and 0.30 may reflect a genuine limitation of
   this strategy (bull-market dependence) rather than overfitting. Continue paper
   trading and evaluate whether this limitation manifests in forward performance.

## Full results

See `autoresearch/notes/morning_report_s31.md` for complete tables and analysis.
Raw experiment data in `autoresearch/notes/session31_sweeps/` (4 JSON files).
