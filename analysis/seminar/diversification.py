"""WS3 / Session-4 diversification — cross-alpha correlation + Carver multipliers.

Three read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. CROSS-ALPHA (CROSS-BOOK) CORRELATION. Build each book's STANDALONE weekly simple
   long/short return via `build_carry_sleeve_returns(book_scores[b], price_panel, 0.0)`
   for b in {tf, ct, fc}, then report the 3x3 correlation matrix and confirm every
   pairwise |corr| < 0.70. Session-4 convention (and PRISM's own orthogonality gate):
   mature shops disallow alphas correlated > ~0.70 to existing ones. Flag any pair >= 0.70.

2. CARVER DIVERSIFICATION MULTIPLIERS (Carver, *Systematic Trading* / *Advanced Futures*):
     (a) Instrument Diversification Multiplier  IDM = 1 / sqrt(w' C w), w = equal weights
         across the 18 assets, C = correlation matrix of weekly asset returns. IDM is the
         ratio of a diversified portfolio's risk to the weighted-average instrument risk;
         IDM = 1 for perfectly correlated instruments, sqrt(N) for independent.
     (b) EFFECTIVE N = 1 / Σ w_i^2 using PRISM's average |daily weight| (normalized),
         plus a correlation-adjusted effective N = (Σ w_i)^2 / (w' C w) for the same w.
     (c) Comparison to the constructor's `_correlation_adjusted_divisor(N, avg_corr)` and
         the rolling Ledoit-Wolf correlation (`compute_rolling_lw_corr`): report avg_corr,
         the divisor sqrt(N/(1+(N-1)ρ)) vs. the naive sqrt(N).

3. FORECAST DIVERSIFICATION MULTIPLIER (FDM). The 3 books' standalone-return correlation
   matrix C_f -> FDM = 1 / sqrt(f' C_f f) with equal book weights (Carver). FDM > 1 means
   blending the three books reduces forecast noise.

DISCIPLINE: causal, descriptive — no Sharpe-maximizing sweeps. Standalone book returns are
the orthogonality diagnostic (zero cost, gross-normalized, lagged). N=18 assets / 3 books
is small; correlation estimates are noisy. We reuse the production constructor helpers
rather than re-deriving them.

References: Carver, *Systematic Trading* (IDM/FDM); Ledoit & Wolf (2004); PRISM
`src/portfolio/constructor.py`.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running as a script (see risk_model.py for rationale).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis.seminar._common import OUT, RULE, load_state  # noqa: E402
from src.macro.carry_sleeve import build_carry_sleeve_returns  # noqa: E402
from src.portfolio.constructor import (  # noqa: E402
    _correlation_adjusted_divisor,
    compute_rolling_lw_corr,
)

logging.basicConfig(level=logging.ERROR)

BOOKS = ["tf", "ct", "fc"]
CORR_GATE = 0.70


def _book_returns(state) -> pd.DataFrame:
    """Standalone weekly-simple L/S return per book (zero cost, gross-norm, lagged)."""
    cols = {}
    for b in BOOKS:
        cols[b] = build_carry_sleeve_returns(
            state.book_scores[b], state.price_panel, 0.0, rule=RULE
        )
    return pd.DataFrame(cols).dropna(how="all")


def cross_book_corr(state) -> dict:
    br = _book_returns(state).dropna()
    C = br.corr()
    # max absolute OFF-diagonal correlation
    off = C.where(~np.eye(len(C), dtype=bool))
    max_abs = float(np.nanmax(np.abs(off.values)))
    flagged = [
        f"{a}-{b}"
        for i, a in enumerate(C.index)
        for j, b in enumerate(C.columns)
        if j > i and abs(C.iloc[i, j]) >= CORR_GATE
    ]
    return {
        "n_weeks": int(len(br)),
        "matrix": {a: {b: round(float(C.loc[a, b]), 4) for b in C.columns} for a in C.index},
        "max_abs": round(max_abs, 4),
        "all_below_0p7": bool(max_abs < CORR_GATE),
        "flagged_pairs": flagged,
    }


def _weekly_asset_returns(state) -> pd.DataFrame:
    wk = np.exp(state.returns_panel.resample(RULE).sum()) - 1.0
    return wk.dropna(how="any")


def carver_multipliers(state) -> dict:
    panel = _weekly_asset_returns(state)
    assets = list(panel.columns)
    n = len(assets)
    C = panel.corr().values

    # ---- (a) IDM = 1 / sqrt(w' C w), equal weights ----
    w_eq = np.full(n, 1.0 / n)
    port_var_unit = float(w_eq @ C @ w_eq)  # variance of the equal-weight book in "unit-vol" space
    idm = float(1.0 / np.sqrt(port_var_unit)) if port_var_unit > 1e-12 else float("nan")

    # ---- (b) Effective N from PRISM's average |daily weight| ----
    abs_w = state.daily_weights.abs().mean(axis=0)               # per-asset mean |weight|
    abs_w = abs_w.reindex(assets).fillna(0.0)
    p = abs_w / abs_w.sum() if abs_w.sum() > 1e-12 else abs_w
    eff_n_naive = float(1.0 / np.sum(p.values ** 2)) if np.sum(p.values ** 2) > 0 else float("nan")
    # correlation-adjusted effective N for the SAME weight profile p:
    #   N_eff,corr = (Σ p)^2 / (p' C p)  (=(1)^2 / p'Cp since Σp=1) -> "number of independent bets"
    pCp = float(p.values @ C @ p.values)
    eff_n_corr = float(1.0 / pCp) if pCp > 1e-12 else float("nan")

    # ---- (c) constructor divisor comparison at the realized avg correlation ----
    # average off-diagonal pairwise correlation of the weekly panel
    off = C[~np.eye(n, dtype=bool)]
    avg_corr_static = float(np.nanmean(off))
    # rolling LW correlation (production estimator) — report its time-mean as the avg_corr
    roll_corr = compute_rolling_lw_corr(state.returns_panel, window=63, refit_freq=7)
    avg_corr_lw = float(roll_corr.mean())
    div_mult = float(_correlation_adjusted_divisor(n, avg_corr_lw))
    naive_sqrtN = float(np.sqrt(n))

    return {
        "n_assets": n,
        "idm": round(idm, 4),
        "effective_n": {
            "naive": round(eff_n_naive, 4),
            "corr_adjusted": round(eff_n_corr, 4),
            "note": "from PRISM average |daily weight| profile (normalized)",
        },
        "constructor_divisor": {
            "avg_corr_static_panel": round(avg_corr_static, 4),
            "avg_corr_rolling_lw": round(avg_corr_lw, 4),
            "div_mult": round(div_mult, 4),
            "naive_sqrtN": round(naive_sqrtN, 4),
            "div_mult_uses": "rolling LW avg_corr",
        },
    }


def forecast_dm(state) -> dict:
    """FDM = 1 / sqrt(f' C_f f), equal book weights, C_f = book standalone-return corr."""
    br = _book_returns(state).dropna()
    Cf = br.corr().values
    k = Cf.shape[0]
    f_eq = np.full(k, 1.0 / k)
    var_unit = float(f_eq @ Cf @ f_eq)
    fdm = float(1.0 / np.sqrt(var_unit)) if var_unit > 1e-12 else float("nan")
    return {
        "n_books": int(k),
        "fdm": round(fdm, 4),
        "avg_book_corr": round(float(np.nanmean(Cf[~np.eye(k, dtype=bool)])), 4),
    }


def main() -> None:
    state = load_state()

    cbc = cross_book_corr(state)
    cm = carver_multipliers(state)
    fdm = forecast_dm(state)

    print("=" * 70)
    print("WS3 DIVERSIFICATION  (cross-alpha corr + Carver IDM/FDM)")
    print("=" * 70)

    print(f"\n[1] CROSS-BOOK (CROSS-ALPHA) CORRELATION  "
          f"(standalone L/S returns, n={cbc['n_weeks']} weeks)")
    M = cbc["matrix"]
    hdr = "        " + "".join(f"{b:>9s}" for b in BOOKS)
    print(hdr)
    for a in BOOKS:
        row = "".join(f"{M[a][b]:>9.3f}" for b in BOOKS)
        print(f"    {a:>3s} {row}")
    print(f"    max |off-diagonal corr| = {cbc['max_abs']:.3f}  "
          f"(gate {CORR_GATE:.2f}) -> "
          f"{'PASS all < 0.70' if cbc['all_below_0p7'] else 'FAIL: ' + ','.join(cbc['flagged_pairs'])}")

    print(f"\n[2] CARVER DIVERSIFICATION MULTIPLIERS  ({cm['n_assets']} assets)")
    print(f"    (a) Instrument DM (IDM) = 1/sqrt(w'Cw), equal wts : {cm['idm']:.3f}")
    en = cm["effective_n"]
    print(f"    (b) Effective N (PRISM avg |weight| profile):")
    print(f"          naive  1/Σw_i^2          : {en['naive']:.2f}")
    print(f"          corr-adjusted 1/(p'Cp)   : {en['corr_adjusted']:.2f}")
    cd = cm["constructor_divisor"]
    print(f"    (c) constructor divisor comparison:")
    print(f"          avg corr (static panel)  : {cd['avg_corr_static_panel']:.3f}")
    print(f"          avg corr (rolling LW)    : {cd['avg_corr_rolling_lw']:.3f}")
    print(f"          div = sqrt(N/(1+(N-1)ρ)) : {cd['div_mult']:.3f}   "
          f"(naive sqrt(N) = {cd['naive_sqrtN']:.3f})")

    print(f"\n[3] FORECAST DIVERSIFICATION MULTIPLIER (FDM)  ({fdm['n_books']} books)")
    print(f"    FDM = 1/sqrt(f'C_f f), equal book wts : {fdm['fdm']:.3f}  "
          f"(avg book corr {fdm['avg_book_corr']:.3f})")

    summary = (
        f"Cross-book standalone L/S returns are well-separated: max pairwise |corr| "
        f"{cbc['max_abs']:.2f} < {CORR_GATE:.2f} gate "
        f"({'PASS' if cbc['all_below_0p7'] else 'FAIL'}). "
        f"IDM={cm['idm']:.2f} across {cm['n_assets']} assets (vs naive sqrt(N)="
        f"{cm['constructor_divisor']['naive_sqrtN']:.2f}); the realized avg pairwise corr "
        f"is {cm['constructor_divisor']['avg_corr_rolling_lw']:.2f} (rolling LW), giving a "
        f"correlation-adjusted sizing divisor {cm['constructor_divisor']['div_mult']:.2f} "
        f"— well below the naive sqrt(N), i.e. crypto's high cross-correlation sharply "
        f"limits the diversification benefit. PRISM's effective N is "
        f"{cm['effective_n']['naive']:.1f} (naive) / {cm['effective_n']['corr_adjusted']:.1f} "
        f"(corr-adjusted). FDM={fdm['fdm']:.2f} across the 3 books "
        f"(avg book corr {fdm['avg_book_corr']:.2f}). N=18/3 is small; descriptive only."
    )
    print(f"\nSUMMARY: {summary}")

    out = {
        "cross_book_corr": cbc,
        "idm": cm["idm"],
        "effective_n": cm["effective_n"],
        "constructor_divisor": cm["constructor_divisor"],
        "fdm": fdm,
        "summary": summary,
    }
    path = OUT / "diversification.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
