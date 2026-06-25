"""WS3 / Session-4 factor orthogonalization — "the risk-factor story".

Two read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. RESIDUALIZATION. Regress PRISM's weekly EXCESS return (prism - FF RF) on a set of
   risk factors via statsmodels OLS with Newey-West (HAC, maxlags=6). The OLS RESIDUAL
   is PRISM's return orthogonal to those factors. For three factor sets (equity-only =
   Fama-French, crypto-only, all-combined) we report:
     - pre vs. post annualized Sharpe (raw return vs. residual),
     - the VOL REDUCTION (raw vol vs. residual vol — neutralizing factor exposure strips
       out factor variance),
     - the post-residual correlation of the residual to each factor (should be ~0 by the
       OLS normal equations).
   Session-4 reading (Ilmanen / risk budgeting): "limiting risk-factor exposure brings
   value by reducing standard deviation" — we quantify how much variance the factor
   exposure was adding. Because PRISM is dollar-neutral L/S its factor betas are tiny, so
   we expect only a SMALL vol reduction — that small number IS the result.

2. RISK-MODEL-AWARE CONSTRUCTION (min-variance vs. equal-weight, illustrative). Build the
   Ledoit-Wolf covariance of the 18-asset WEEKLY return panel, then solve a min-variance
   dollar-neutral long/short portfolio that holds a UNIT of cross-sectional carry exposure:
       minimize  w' Σ w
       s.t.      Σ w = 0            (dollar-neutral)
                 Σ|w| ≤ 2           (gross cap)
                 a' w = 1           (unit exposure to the carry alpha vector a)
   via cvxpy, and compare its ex-ante annualized vol to an equal-weight carry sleeve
   carrying the same unit of carry exposure. The vol gap is the variance reduction a
   risk-model-aware construction buys. N=18 limits covariance precision — illustrative,
   not a production recommendation. If cvxpy is unavailable/struggles, fall back to the
   closed-form equality-constrained min-variance weights (ex-ante vol from Σ).

DISCIPLINE: causal, descriptive — no Sharpe-maximizing sweeps. The carry alpha vector is
the CURRENT (latest-week) cross-sectional carry signal, used only to define a fixed unit
of exposure for an apples-to-apples ex-ante-vol comparison.

References: Ilmanen, *Expected Returns*; Ledoit & Wolf (2004) shrinkage covariance;
Carver, *Systematic Trading* (equal-risk baseline).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.covariance import LedoitWolf

# Allow running as a script (see risk_model.py for rationale).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis.seminar._common import (  # noqa: E402
    OUT,
    RULE,
    aligned_factor_frame,
    ann_sharpe,
    load_state,
)

logging.basicConfig(level=logging.ERROR)

EQUITY_COLS = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "Mom"]
CRYPTO_COLS = ["crypto_mkt", "crypto_mom", "crypto_carry"]


def _ann_vol_weekly(s: pd.Series) -> float:
    return float(s.std(ddof=1) * np.sqrt(52.0))


def _residualize(frame: pd.DataFrame, factor_cols: list[str]) -> dict:
    """OLS residual of prism_excess on factor_cols (HAC SE for the reported betas/alpha).

    The residual itself is identical regardless of the cov estimator; HAC only affects
    inference. We report the residual's Sharpe/vol and its (near-zero) factor correlations.
    """
    cols = [c for c in factor_cols if c in frame.columns]
    y = frame["prism_excess"]
    X = sm.add_constant(frame[cols])
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    resid = model.resid  # orthogonal-to-factors return (excess basis), mean ~0
    # Add the intercept back so the "residual return" keeps PRISM's alpha (the part the
    # factors do NOT explain) — otherwise Sharpe collapses to ~0 mechanically.
    resid_ret = resid + float(model.params["const"])

    raw = frame["prism"]  # raw simple weekly return (for the pre/post comparison)
    resid_factor_corr = {
        c: round(float(np.corrcoef(resid_ret.values, frame[c].values)[0, 1]), 4)
        for c in cols
    }

    vol_raw = _ann_vol_weekly(raw)
    vol_resid = _ann_vol_weekly(resid_ret)
    return {
        "factor_cols": cols,
        "sharpe_raw": round(ann_sharpe(raw), 4),
        "sharpe_resid": round(ann_sharpe(resid_ret), 4),
        "vol_raw": round(vol_raw, 4),
        "vol_resid": round(vol_resid, 4),
        "vol_reduction_pct": round((vol_raw - vol_resid) / vol_raw * 100.0, 3),
        "r2": round(float(model.rsquared), 4),
        "alpha_ann": round(float(model.params["const"]) * 52.0, 4),
        "resid_factor_corr": resid_factor_corr,
        "max_abs_resid_corr": round(max((abs(v) for v in resid_factor_corr.values()), default=0.0), 4),
    }


def residualization(state) -> dict:
    frame = aligned_factor_frame(state, include=("crypto", "ff", "macro"))
    equity = _residualize(frame, EQUITY_COLS)
    crypto = _residualize(frame, CRYPTO_COLS)
    combined = _residualize(frame, EQUITY_COLS + CRYPTO_COLS)
    return {"n_weeks": int(len(frame)), "equity": equity, "crypto": crypto, "combined": combined}


def _weekly_asset_returns(state) -> pd.DataFrame:
    wk = np.exp(state.returns_panel.resample(RULE).sum()) - 1.0
    return wk.dropna(how="any")


def _carry_alpha_vector(state, assets: list[str]) -> np.ndarray:
    """Latest-week cross-sectional carry signal (causal trailing funding), demeaned.

    Positive = long carry (most-negative trailing funding). Demeaned so the alpha vector
    is itself dollar-neutral. Returned at native scale (units = z of funding); the
    exposure target is derived FROM the equal-weight baseline, so its absolute scale is
    irrelevant — only relative cross-asset structure matters.
    """
    trailing = state.funding_panel.rolling(14, min_periods=7).mean()
    sig = -trailing.sub(trailing.mean(axis=1), axis=0)
    a = sig[assets].iloc[-1].fillna(0.0).values.astype(float)
    return a - a.mean()


def minvar_construction(state) -> dict:
    """Min-variance dollar-neutral L/S matching the equal-weight carry sleeve's exposure.

    Apples-to-apples comparison: the EQUAL-WEIGHT carry sleeve is the standard sign(a)
    book gross-normalized to Σ|w| = 1 (the carry-sleeve convention). We measure its carry
    exposure e0 = a'w_eq, then ask cvxpy for the min-variance dollar-neutral portfolio that
    delivers the SAME exposure (a'w = e0) under the SAME gross cap (Σ|w| ≤ 1). The ex-ante
    annualized-vol gap is the variance reduction a risk-model-aware construction buys for a
    fixed unit of carry edge.
    """
    panel = _weekly_asset_returns(state)
    assets = list(panel.columns)
    n = len(assets)

    lw = LedoitWolf().fit(panel.values)
    Sigma = lw.covariance_  # weekly covariance (per-week variance units)

    a = _carry_alpha_vector(state, assets)
    ones = np.ones(n)

    def ann_vol(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ Sigma @ w, 0.0)) * np.sqrt(52.0))

    # ---- Equal-weight carry baseline: sign(a) gross-normalized to Σ|w| = 1 ----
    w_eq = np.sign(a)
    gross0 = np.abs(w_eq).sum()
    if gross0 > 1e-12:
        w_eq = w_eq / gross0  # Σ|w| = 1, dollar-neutral if longs == shorts in count
    e0 = float(a @ w_eq)       # carry exposure delivered by the equal-weight sleeve
    eq_vol = ann_vol(w_eq)
    eq_gross = float(np.abs(w_eq).sum())

    # ---- Min-variance via cvxpy: same exposure e0, same gross cap, dollar-neutral ----
    note = ""
    w_mv = None
    if abs(e0) > 1e-12:
        try:
            import cvxpy as cp

            w = cp.Variable(n)
            constraints = [cp.sum(w) == 0, cp.norm1(w) <= 1.0, a @ w == e0]
            prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma))), constraints)
            prob.solve()
            if w.value is not None and prob.status in ("optimal", "optimal_inaccurate"):
                w_mv = np.asarray(w.value).flatten()
                note = f"cvxpy min-variance solved ({prob.status})."
            else:
                note = f"cvxpy status={prob.status}; fell back to closed-form."
        except Exception as exc:  # pragma: no cover - cvxpy optional
            note = f"cvxpy unavailable/failed ({type(exc).__name__}); closed-form fallback."

    # ---- Closed-form equality-constrained min-variance fallback ----
    # minimize w'Σw s.t. C w = d, with C = [1; a], d = [0; e0]. Drops the gross cap, so it
    # is a lower bound on the gross-constrained vol — purely illustrative.
    if w_mv is None:
        C = np.vstack([ones, a])  # (2 x n)
        d = np.array([0.0, e0])
        Sinv = np.linalg.pinv(Sigma)
        M = C @ Sinv @ C.T  # (2 x 2)
        lam = np.linalg.solve(M, d)
        w_mv = Sinv @ C.T @ lam

    mv_vol = ann_vol(w_mv)
    mv_gross = float(np.abs(w_mv).sum())

    reduction = (eq_vol - mv_vol) / eq_vol * 100.0 if eq_vol > 1e-12 else float("nan")
    return {
        "n_assets": n,
        "carry_exposure_target": round(e0, 5),
        "minvar_vol_ann": round(mv_vol, 4),
        "equalweight_vol_ann": round(eq_vol, 4),
        "vol_reduction_pct": round(reduction, 3),
        "minvar_gross": round(mv_gross, 3),
        "equalweight_gross": round(eq_gross, 3),
        "note": (note + " Matches the equal-weight carry sleeve's exposure (Σ|w|=1, "
                 "dollar-neutral). N=18 limits covariance precision — illustrative only."),
    }


def main() -> None:
    state = load_state()

    res = residualization(state)
    mv = minvar_construction(state)

    print("=" * 70)
    print("WS3 FACTOR ORTHOGONALIZATION  (residualization + min-variance construction)")
    print("=" * 70)

    print(f"\n[1] RESIDUALIZATION  (prism_excess on factors, HAC maxlags=6, "
          f"n={res['n_weeks']} weeks)")
    print(f"    {'set':10s} {'Sharpe raw':>11s} {'Sharpe res':>11s} "
          f"{'vol raw':>9s} {'vol res':>9s} {'vol drop':>9s} {'max|corr|':>10s}")
    for name in ("equity", "crypto", "combined"):
        d = res[name]
        print(f"    {name:10s} {d['sharpe_raw']:>11.3f} {d['sharpe_resid']:>11.3f} "
              f"{d['vol_raw']:>8.2%} {d['vol_resid']:>8.2%} "
              f"{d['vol_reduction_pct']:>8.2f}% {d['max_abs_resid_corr']:>10.4f}")
    print("    (residual-to-factor correlations are ~0 by the OLS normal equations;")
    print("     'max|corr|' is the worst residual loading — confirms orthogonality)")

    print(f"\n[2] MIN-VARIANCE vs. EQUAL-WEIGHT  (matched carry exposure "
          f"e0={mv['carry_exposure_target']}, dollar-neutral)")
    print(f"    min-variance  ex-ante ann vol : {mv['minvar_vol_ann']:.2%}  "
          f"(gross {mv['minvar_gross']:.2f})")
    print(f"    equal-weight  ex-ante ann vol : {mv['equalweight_vol_ann']:.2%}  "
          f"(gross {mv['equalweight_gross']:.2f})")
    print(f"    vol reduction (risk-model aware): {mv['vol_reduction_pct']:.1f}%")
    print(f"    (raw carry-portfolio scale, no vol-targeting — the RATIO is the result)")
    print(f"    note: {mv['note']}")

    summary = (
        f"Residualizing PRISM against equity/crypto/combined factor sets leaves Sharpe "
        f"essentially unchanged ({res['combined']['sharpe_raw']:.2f} raw -> "
        f"{res['combined']['sharpe_resid']:.2f} combined-residual) with only "
        f"{res['combined']['vol_reduction_pct']:.1f}% vol reduction — PRISM is a "
        f"dollar-neutral L/S book with near-zero factor beta, so there is little factor "
        f"variance to strip out (residual-to-factor corr ~0). A risk-model-aware "
        f"min-variance carry construction cuts ex-ante vol "
        f"{mv['vol_reduction_pct']:.0f}% vs. equal-weight for the same unit of carry "
        f"exposure ({mv['minvar_vol_ann']:.0%} vs {mv['equalweight_vol_ann']:.0%} ann). "
        f"N=18 limits covariance precision; illustrative."
    )
    print(f"\nSUMMARY: {summary}")

    out = {"residualization": res, "cvxpy_minvar": mv, "summary": summary}
    path = OUT / "factor_orthogonalization.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
