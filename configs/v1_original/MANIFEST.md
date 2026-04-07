# Config v1 — Original (Pre-Extended Backtest)

**Frozen:** 2026-04-06
**Source commit:** 8542e70
**Status:** Baseline. All validation from CLAUDE.md refers to this config.

## Validation Results (2022-01 to 2026-04, 208 weeks)
- Sharpe: 1.25 | CAGR: 23.3% | MaxDD: -15.6%
- PBO: 0.250 | CPCV: 15/15 positive (100%), mean SR 1.365
- Parameter count: 13/25

## Validation Results (Extended 2019-11 to 2026-04, 321 weeks)
- Sharpe: 1.568 | CAGR: 31.5% | MaxDD: -18.5%
- PBO: 0.250 | CPCV: 15/15 positive (100%), mean SR 1.603
- Q4 Sharpe: 0.56 | Decay slope: -0.475 SR/yr

## Signal Books
- TFL: 5 components, fixed weights (35/25/15/10/15), no IC gating
- TFS: 4 components, 4/4 multi-confirm gate, fixed weights
- CTL: 4 components, >=2/4 activation gate, fixed weights
- CTS: 4 components, min-of-components blend, >=2/4 activation gate

## Template Weights (locked)
- Trending: TFL 0.55, TFS 0.20, CTL 0.15, CTS 0.10
- Choppy:   TFL 0.15, TFS 0.08, CTL 0.45, CTS 0.32
- Stress:   TFL 0.20, TFS 0.05, CTL 0.55, CTS 0.20

## Files
- books/tfl.py, tfs.py, ctl.py, cts.py
- regime/templates.py
