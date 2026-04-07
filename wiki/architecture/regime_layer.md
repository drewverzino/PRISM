# Regime Layer Architecture
**Type:** architecture  **Updated:** 2026-04-07  
**Tags:** #regime #hmm #rule-based #templates #blender

## Summary
3-state regime classifier combining a rule-based gate (ADX + vol ratio + breadth) with a 3-state diagonal Gaussian HMM. States: Trending (~21%), Choppy (~75%), Stress (~3%). Regime-conditional book weights are fixed templates derived from first principles — never optimized.

## Findings

### Rule-Based Classifier (`src/regime/rule_based.py`)
- **Trending:** ADX(14) > 28, breadth > 0.55, vol_ratio(30d/90d) < 1.3
- **Stress:** vol_ratio > 1.3 OR extreme funding
- **Choppy:** everything else
- 2-period persistence filter prevents rapid state switching

### HMM (`src/regime/hmm.py`)
- 3-state diagonal Gaussian HMM on [daily return, 30d vol, 20d autocorr]
- Monthly refit on 2-year rolling window. 20 random restarts.
- States sorted by emission variance ascending: Trend=0, Chop=1, Stress=2 (prevents label switching)
- Warm-start from previous parameters

### Blender (`src/regime/blender.py`)
- Blends rule-based (hard) and HMM (soft posterior) outputs
- Falls back to rule-based when primary HMM state disagrees with rule-based state
- Outputs full regime weights DataFrame including `exposure_scalar` column

### Template Weights (`src/regime/templates.py`) — LOCKED
| Regime | TFL | TFS | CTL | CTS | Exposure scalar |
|--------|-----|-----|-----|-----|-----------------|
| Trending | 0.55 | 0.20 | 0.15 | 0.10 | 1.00 |
| Choppy | 0.15 | 0.08 | 0.45 | 0.32 | 0.80 |
| Stress | 0.20 | 0.05 | 0.55 | 0.20 | 0.40 |

Template weights are fixed from first principles — never optimize based on IS results.

### v4 additions
- Choppy exposure scalar increased 0.70 → 0.80 (session 5)
- Exposure scalar v4: BOCPD-informed (tried and kept neutral; exposure stays 0.80 for Choppy)
- Transition probability weighting: implemented in v4, neutral impact

## Cross-references
- [[architecture/signal_books]]
- [[architecture/portfolio_layer]]
- [[performance/v4_current]]
- [[experiments/sessions/session_05]]
