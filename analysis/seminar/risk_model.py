"""WS3 / Session-4 risk model — PCA statistical risk + portfolio variance decomposition.

Two read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. PCA STATISTICAL RISK MODEL (Kritzman & Li 2010, "Skulls, Financial Turbulence,
   and Risk Management"). Standardize each asset's weekly return, fit a PCA on the
   18-asset return matrix, and read off:
     - the eigenvalue spectrum (variance ratio of each principal component),
     - PC1 share — the crypto "market" factor's share of total variance,
     - the ABSORPTION RATIO = fraction of total variance captured by the top-k PCs
       (k = 1, 2, 3, 5). High absorption => tightly coupled market => fragile/systemic
       risk regime.
   Plus a ROLLING absorption ratio (top-5 PCs, 52-week window) time series; report its
   mean / min / max / latest.

2. PORTFOLIO VARIANCE DECOMPOSITION (factor vs. specific, Ilmanen-style risk budgeting).
   Regress PRISM's weekly return on the crypto + Fama-French + macro factor block via
   statsmodels OLS with Newey-West (HAC, maxlags=6) standard errors:
     - R^2  = factor-explained share of variance,
     - 1-R^2 = specific (idiosyncratic) share,
     - per-factor variance contribution ~= beta_f^2 * var(factor_f) / var(prism),
     - factor vs. specific ANNUALIZED vol = sqrt(var * 52).

DISCIPLINE: causal, descriptive — no Sharpe-maximizing sweeps. PCA is fit on the full
sample (a descriptive variance-structure summary, not a predictive model); the rolling
absorption ratio is the causal/time-varying companion. N=18 assets is small, so the
deep eigenvalues (PC10+) are noise; we report the spectrum but interpret only the top PCs.

References: Kritzman & Li (2010); Ilmanen, *Expected Returns* (risk budgeting).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA

# Allow `uv run python analysis/seminar/risk_model.py` (script run as __main__):
# put the repo root on sys.path so `analysis.seminar._common` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis.seminar._common import (
    OUT,
    RULE,
    aligned_factor_frame,
    ann_sharpe,
    load_state,
)

logging.basicConfig(level=logging.ERROR)


def _weekly_asset_returns(state) -> pd.DataFrame:
    """Weekly SIMPLE asset-return panel on the W-SUN grid (from the daily-log panel).

    Resampling the daily-log returns and exponentiating gives a clean weekly simple
    panel with no gaps (the price-pct_change route leaves ~6% NaN from missing closes).
    """
    wk = np.exp(state.returns_panel.resample(RULE).sum()) - 1.0
    return wk.dropna(how="any")


def _standardize(panel: pd.DataFrame) -> np.ndarray:
    """Per-asset z-score (PCA on the correlation matrix, not the covariance — so a
    single high-vol asset does not dominate the leading eigenvector)."""
    mu = panel.mean(axis=0)
    sd = panel.std(axis=0, ddof=0).replace(0.0, 1.0)
    return ((panel - mu) / sd).values


def pca_risk_model(state) -> dict:
    panel = _weekly_asset_returns(state)
    n_obs, n_assets = panel.shape
    Z = _standardize(panel)

    pca = PCA(n_components=n_assets)
    pca.fit(Z)
    vr = pca.explained_variance_ratio_  # sums to 1 by construction

    def absorption(k: int) -> float:
        return float(vr[:k].sum())

    # ---- Rolling absorption ratio: top-5 PCs over a 52-week trailing window ----
    # Kritzman-Li systemic-risk gauge. Each window is standardized within-window
    # (causal: uses only returns inside that window), fit a PCA, sum the top-5 ratios.
    win = 52
    n_top = min(5, n_assets)
    roll_idx, roll_val = [], []
    arr = panel.values
    for end in range(win, n_obs + 1):
        block = arr[end - win:end]
        mu = block.mean(axis=0)
        sd = block.std(axis=0, ddof=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        zb = (block - mu) / sd
        try:
            p = PCA(n_components=n_top).fit(zb)
        except Exception:
            continue
        roll_idx.append(panel.index[end - 1])
        roll_val.append(float(p.explained_variance_ratio_[:n_top].sum()))
    roll = pd.Series(roll_val, index=pd.DatetimeIndex(roll_idx), name="absorption_top5")

    return {
        "n_obs": int(n_obs),
        "n_assets": int(n_assets),
        "variance_ratio": [round(float(x), 4) for x in vr],
        "pc1_share": round(absorption(1), 4),
        "absorption_top1": round(absorption(1), 4),
        "absorption_top2": round(absorption(2), 4),
        "absorption_top3": round(absorption(3), 4),
        "absorption_top5": round(absorption(min(5, n_assets)), 4),
        "rolling_absorption": {
            "window_weeks": win,
            "n_top_pcs": int(n_top),
            "mean": round(float(roll.mean()), 4),
            "min": round(float(roll.min()), 4),
            "max": round(float(roll.max()), 4),
            "latest": round(float(roll.iloc[-1]), 4),
            "latest_date": str(roll.index[-1].date()),
        },
    }


def variance_decomposition(state) -> dict:
    """Factor vs. specific variance of PRISM's weekly return, HAC OLS (maxlags=6)."""
    frame = aligned_factor_frame(state, include=("crypto", "ff", "macro"))
    factor_cols = [
        "crypto_mkt", "crypto_mom", "crypto_carry",
        "Mkt_RF", "SMB", "HML", "RMW", "CMA", "Mom",
        "dxy", "gold", "vix_chg", "rates_chg",
    ]
    factor_cols = [c for c in factor_cols if c in frame.columns]

    y = frame["prism_excess"]
    X = sm.add_constant(frame[factor_cols])
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    r2 = float(model.rsquared)
    var_prism = float(y.var(ddof=1))

    # Per-factor variance share ~= beta_f^2 * var(factor_f) / var(prism). This ignores
    # cross-factor covariance, so the per-factor shares need not sum to R^2; it is the
    # standalone marginal-variance contribution of each factor exposure.
    per_factor = {}
    for c in factor_cols:
        beta = float(model.params[c])
        var_f = float(frame[c].var(ddof=1))
        per_factor[c] = round((beta ** 2) * var_f / var_prism, 4)

    factor_var = r2 * var_prism
    specific_var = (1.0 - r2) * var_prism
    factor_vol_ann = float(np.sqrt(max(factor_var, 0.0) * 52.0))
    specific_vol_ann = float(np.sqrt(max(specific_var, 0.0) * 52.0))
    total_vol_ann = float(np.sqrt(var_prism * 52.0))

    return {
        "n_weeks": int(model.nobs),
        "n_factors": len(factor_cols),
        "factor_cols": factor_cols,
        "r2_factor": round(r2, 4),
        "specific_share": round(1.0 - r2, 4),
        "per_factor_var_share": per_factor,
        "factor_vol_ann": round(factor_vol_ann, 4),
        "specific_vol_ann": round(specific_vol_ann, 4),
        "total_vol_ann": round(total_vol_ann, 4),
        "alpha_ann": round(float(model.params["const"]) * 52.0, 4),
        "alpha_t": round(float(model.tvalues["const"]), 2),
    }


def main() -> None:
    state = load_state()

    pca = pca_risk_model(state)
    vd = variance_decomposition(state)

    print("=" * 70)
    print("WS3 RISK MODEL  (PCA statistical risk + variance decomposition)")
    print("=" * 70)

    print(f"\n[1] PCA STATISTICAL RISK MODEL  "
          f"(n={pca['n_obs']} weekly obs, {pca['n_assets']} assets, "
          f"correlation-matrix PCA)")
    print("    Eigenvalue spectrum (variance ratio per PC):")
    vr = pca["variance_ratio"]
    for i in range(0, len(vr), 6):
        chunk = vr[i:i + 6]
        labels = "  ".join(f"PC{j + 1:>2}={chunk[k]:.3f}" for k, j in enumerate(range(i, i + len(chunk))))
        print(f"      {labels}")
    print(f"\n    PC1 share (crypto 'market' factor) : {pca['pc1_share']:.1%}")
    print(f"    Absorption ratio  top-1 : {pca['absorption_top1']:.1%}")
    print(f"    Absorption ratio  top-2 : {pca['absorption_top2']:.1%}")
    print(f"    Absorption ratio  top-3 : {pca['absorption_top3']:.1%}")
    print(f"    Absorption ratio  top-5 : {pca['absorption_top5']:.1%}")
    ra = pca["rolling_absorption"]
    print(f"\n    Rolling absorption (top-5 PCs, {ra['window_weeks']}-wk window):")
    print(f"      mean={ra['mean']:.1%}  min={ra['min']:.1%}  max={ra['max']:.1%}  "
          f"latest={ra['latest']:.1%} ({ra['latest_date']})")

    print(f"\n[2] PORTFOLIO VARIANCE DECOMPOSITION  (factor vs. specific, HAC maxlags=6)")
    print(f"    n={vd['n_weeks']} weekly obs, {vd['n_factors']} factors "
          f"(crypto + Fama-French + macro)")
    print(f"    R^2 (factor-explained variance share) : {vd['r2_factor']:.1%}")
    print(f"    1-R^2 (specific / idiosyncratic share): {vd['specific_share']:.1%}")
    print(f"    Factor   annualized vol : {vd['factor_vol_ann']:.2%}")
    print(f"    Specific annualized vol : {vd['specific_vol_ann']:.2%}")
    print(f"    Total    annualized vol : {vd['total_vol_ann']:.2%}")
    print(f"    Residual alpha (ann)    : {vd['alpha_ann']:+.2%}  (t={vd['alpha_t']})")
    print("    Top per-factor variance contributions (standalone, beta^2*var_f/var_p):")
    top = sorted(vd["per_factor_var_share"].items(), key=lambda kv: -kv[1])[:6]
    for name, share in top:
        print(f"      {name:12s} {share:.1%}")

    summary = (
        f"PCA: PC1 (crypto market) explains {pca['pc1_share']:.0%} of cross-asset variance; "
        f"top-5 absorption {pca['absorption_top5']:.0%} (rolling 52wk mean "
        f"{ra['mean']:.0%}, range {ra['min']:.0%}-{ra['max']:.0%}, latest {ra['latest']:.0%}). "
        f"Variance decomposition: factors explain {vd['r2_factor']:.0%} of PRISM's "
        f"weekly variance ({vd['factor_vol_ann']:.0%} ann factor vol) and {vd['specific_share']:.0%} "
        f"is specific/idiosyncratic ({vd['specific_vol_ann']:.0%} ann specific vol), "
        f"with residual alpha {vd['alpha_ann']:+.0%} (t={vd['alpha_t']}). "
        f"N=18 assets limits deep-eigenvalue precision; descriptive only."
    )
    print(f"\nSUMMARY: {summary}")

    out = {"pca": pca, "variance_decomp": vd, "summary": summary}
    path = OUT / "risk_model.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
