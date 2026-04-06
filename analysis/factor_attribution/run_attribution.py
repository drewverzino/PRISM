"""Factor attribution analysis for PRISM weekly returns.

Answers: Is PRISM's alpha idiosyncratic, or is it loading on known
crypto factors (momentum, carry, volatility, market beta, size)?

Usage
-----
    uv run python analysis/factor_attribution/run_attribution.py

Outputs (all written to analysis/factor_attribution/)
------------------------------------------------------
    single_factor_summary.csv   -- alpha, beta, t-stats, R^2 per factor
    multi_factor_summary.csv    -- multi-factor regression table
    factor_neutral_returns.csv  -- weekly residual (factor-stripped) returns
    factor_regressions.png      -- scatter plots: PRISM vs each factor
    rolling_betas.png           -- rolling 26-week factor betas
    alpha_decomp.png            -- bar chart: factor contributions to total return
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must come before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# -- project root on path ---------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH as _DB_PATH_DEFAULT, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.cli import _run_pipeline

OUT_DIR = Path(__file__).parent
SYMBOLS = DEFAULT_SYMBOLS  # BTC ETH SOL AVAX LINK
START = "2022-01-01"
END = "2026-01-01"

# Worktrees share the data directory with the main repo — fall back to main if needed.
_MAIN_DB = ROOT.parent.parent.parent / "data" / "prism.db"  # PRISM/data/prism.db
if not _DB_PATH_DEFAULT.exists() and _MAIN_DB.exists():
    DB_PATH = _MAIN_DB
else:
    DB_PATH = _DB_PATH_DEFAULT


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def _ols_hac(
    y: pd.Series,
    X: pd.DataFrame,
    maxlags: int = 4,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS with Newey-West HAC standard errors (handles serial correlation)."""
    X_const = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def _rolling_beta(y: pd.Series, x: pd.Series, window: int = 26) -> pd.Series:
    """Rolling OLS beta of y on x (no constant) over a sliding window."""
    betas: dict[pd.Timestamp, float] = {}
    for i in range(window, len(y) + 1):
        y_w = y.iloc[i - window : i].values
        x_w = x.iloc[i - window : i].values
        var_x = np.var(x_w)
        if var_x < 1e-12:
            betas[y.index[i - 1]] = np.nan
            continue
        betas[y.index[i - 1]] = float(np.cov(y_w, x_w)[0, 1] / var_x)
    return pd.Series(betas, name=x.name)


# ---------------------------------------------------------------------------
# Step 1: Extract PRISM weekly returns
# ---------------------------------------------------------------------------

def extract_prism_returns() -> tuple[pd.Series, FeatureStore]:
    """Run the full PRISM pipeline and return (weekly_returns, feature_store).

    Returns
    -------
    weekly_rets : pd.Series
        Index = rebalance dates (weekly), values = net-of-cost simple returns.
    fs : FeatureStore
        Reused for factor construction to avoid double DB queries.
    """
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, START, END)
    print("Running PRISM pipeline (this takes ~60-90 seconds)...")
    weekly_rets, _rule_states, fs = _run_pipeline(fs, SYMBOLS)
    # Normalise index to DatetimeIndex (pipeline may return string-indexed Series)
    weekly_rets.index = pd.DatetimeIndex(weekly_rets.index)
    print(f"  PRISM returns: {len(weekly_rets)} weekly observations")
    print(f"  Period: {weekly_rets.index[0].date()} -> {weekly_rets.index[-1].date()}")
    return weekly_rets, fs


# ---------------------------------------------------------------------------
# Step 2: Build factor return series
# ---------------------------------------------------------------------------

def build_factors(
    fs: FeatureStore,
    rebal_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construct five factor return series aligned to PRISM rebalance dates.

    At each date t the factor signal is formed from data available at t;
    the factor return is the subsequent period's (t -> t+1) performance.
    No lookahead bias: signal uses close_panel.loc[<= t] and return uses
    close_panel.loc[(> t) & (<= t+1)].

    Factor definitions
    ------------------
    btc_mkt   : BTC simple return for the week (pure market factor)
    momentum  : top-2 assets by 28d trailing log-return (long) minus
                bottom-2 (short), equal-weighted each leg
    carry     : top-2 assets by annualised funding rate (long) minus
                bottom-2 (short)
    vol_factor: bottom-2 assets by 21d Parkinson vol (long low-vol) minus
                top-2 (short high-vol)
    size      : BTC+ETH equal-weight (long) minus SOL+AVAX+LINK equal-weight

    Note on top-2/bottom-2: with N=5 assets, top-3 vs bottom-3 creates
    a 1-asset overlap at rank 3. Using top-40%/bottom-40% (2 each) is the
    standard Fama-French small-N convention and produces a clean zero-cost
    long/short portfolio.
    """
    close_panel = pd.DataFrame({s: fs.close(s) for s in SYMBOLS})
    close_panel.index = pd.DatetimeIndex(close_panel.index)

    # -- Weekly simple returns panel (next-period return for each rebal date)
    weekly_ret_rows: dict[pd.Timestamp, dict[str, float]] = {}
    for i in range(len(rebal_dates) - 1):
        t = rebal_dates[i]
        t1 = rebal_dates[i + 1]
        prev = close_panel.loc[close_panel.index <= t]
        window = close_panel.loc[(close_panel.index > t) & (close_panel.index <= t1)]
        if prev.empty or window.empty:
            weekly_ret_rows[t] = {s: np.nan for s in SYMBOLS}
            continue
        entry = prev.iloc[-1]
        exit_ = window.iloc[-1]
        weekly_ret_rows[t] = ((exit_ - entry) / entry.replace(0, np.nan)).to_dict()

    ret_df = pd.DataFrame(weekly_ret_rows).T
    ret_df.index = pd.DatetimeIndex(ret_df.index)

    # -- 1. BTC market factor -----------------------------------------------
    btc_mkt = ret_df["BTC"].rename("btc_mkt")

    # -- 2. Momentum factor (28d trailing log-return) -----------------------
    mom_vals: list[float] = []
    for t in rebal_dates[:-1]:
        prior = close_panel.loc[close_panel.index <= t]
        if len(prior) < 29 or t not in ret_df.index:
            mom_vals.append(np.nan)
            continue
        log_ret_28 = np.log(prior.iloc[-1] / prior.iloc[-29])
        ranked = log_ret_28.rank(ascending=False)  # rank 1 = best momentum
        long_assets = ranked[ranked <= 2].index.tolist()
        short_assets = ranked[ranked >= 4].index.tolist()
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        mom_vals.append(float(long_ret - short_ret))

    momentum = pd.Series(mom_vals, index=rebal_dates[:-1], name="momentum")

    # -- 3. Carry factor (annualised funding rate) --------------------------
    carry_vals: list[float] = []
    for t in rebal_dates[:-1]:
        rates: dict[str, float] = {}
        for s in SYMBOLS:
            fr = fs.funding_rate(s)
            fr.index = pd.DatetimeIndex(fr.index)
            prior = fr.loc[fr.index <= t]
            rates[s] = float(prior.iloc[-1] * 3 * 365) if len(prior) > 0 else np.nan
        rates_s = pd.Series(rates)
        if rates_s.isna().all() or t not in ret_df.index:
            carry_vals.append(np.nan)
            continue
        ranked = rates_s.rank(ascending=False)  # rank 1 = highest carry
        long_assets = ranked[ranked <= 2].index.tolist()
        short_assets = ranked[ranked >= 4].index.tolist()
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        carry_vals.append(float(long_ret - short_ret))

    carry = pd.Series(carry_vals, index=rebal_dates[:-1], name="carry")

    # -- 4. Vol factor (low-vol long / high-vol short) ----------------------
    vol_vals: list[float] = []
    for t in rebal_dates[:-1]:
        vols: dict[str, float] = {}
        for s in SYMBOLS:
            pv = fs.parkinson_vol(s, 21)
            pv.index = pd.DatetimeIndex(pv.index)
            prior = pv.loc[pv.index <= t]
            vols[s] = float(prior.iloc[-1]) if len(prior) > 0 else np.nan
        vols_s = pd.Series(vols)
        if vols_s.isna().all() or t not in ret_df.index:
            vol_vals.append(np.nan)
            continue
        ranked = vols_s.rank(ascending=True)  # rank 1 = lowest vol
        long_assets = ranked[ranked <= 2].index.tolist()   # low vol = long
        short_assets = ranked[ranked >= 4].index.tolist()  # high vol = short
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        vol_vals.append(float(long_ret - short_ret))

    vol_factor = pd.Series(vol_vals, index=rebal_dates[:-1], name="vol_factor")

    # -- 5. Size factor (large-cap long / small-cap short) ------------------
    size_vals: list[float] = []
    for t in rebal_dates[:-1]:
        if t not in ret_df.index:
            size_vals.append(np.nan)
            continue
        large = ret_df.loc[t, ["BTC", "ETH"]].mean()
        small = ret_df.loc[t, ["SOL", "AVAX", "LINK"]].mean()
        size_vals.append(float(large - small))

    size = pd.Series(size_vals, index=rebal_dates[:-1], name="size")

    factors = pd.concat([btc_mkt, momentum, carry, vol_factor, size], axis=1)
    factors.index = pd.DatetimeIndex(factors.index)
    return factors


# ---------------------------------------------------------------------------
# Step 3: Single-factor regressions
# ---------------------------------------------------------------------------

def run_single_factor_regressions(
    y: pd.Series,
    F: pd.DataFrame,
) -> pd.DataFrame:
    """OLS regression of PRISM returns on each factor individually (HAC SEs).

    Returns
    -------
    pd.DataFrame indexed by factor name with columns:
        alpha_weekly, alpha_annualized, beta, t_alpha, t_beta,
        p_alpha, p_beta, r_squared, adj_r_squared
    """
    rows = []
    for factor_name in F.columns:
        x = F[[factor_name]]
        res = _ols_hac(y, x)
        alpha_w = res.params["const"]
        beta = res.params[factor_name]
        rows.append({
            "factor": factor_name,
            "alpha_weekly": round(alpha_w, 6),
            "alpha_annualized": round(alpha_w * 52, 4),
            "beta": round(beta, 4),
            "t_alpha": round(res.tvalues["const"], 3),
            "t_beta": round(res.tvalues[factor_name], 3),
            "p_alpha": round(res.pvalues["const"], 4),
            "p_beta": round(res.pvalues[factor_name], 4),
            "r_squared": round(res.rsquared, 4),
            "adj_r_squared": round(res.rsquared_adj, 4),
        })
    return pd.DataFrame(rows).set_index("factor")


# ---------------------------------------------------------------------------
# Step 4: Multi-factor regression
# ---------------------------------------------------------------------------

def run_multi_factor_regression(
    y: pd.Series,
    F: pd.DataFrame,
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
    """Multi-factor HAC-OLS with all 5 factors simultaneously.

    Returns the statsmodels result object and a tidy summary DataFrame.
    """
    res = _ols_hac(y, F)
    rows = []
    for param in res.params.index:
        display = "alpha" if param == "const" else param
        rows.append({
            "parameter": display,
            "coefficient": round(res.params[param], 6),
            "annualized": round(res.params[param] * 52, 4) if param == "const" else None,
            "t_stat": round(res.tvalues[param], 3),
            "p_value": round(res.pvalues[param], 4),
            "significant_5pct": bool(res.pvalues[param] < 0.05),
        })
    # Add model-level stats as extra rows (object dtype, so mixed types are fine)
    rows.append({"parameter": "r_squared", "coefficient": round(res.rsquared, 4),
                 "annualized": None, "t_stat": None, "p_value": None, "significant_5pct": None})
    rows.append({"parameter": "adj_r_squared", "coefficient": round(res.rsquared_adj, 4),
                 "annualized": None, "t_stat": None, "p_value": None, "significant_5pct": None})
    rows.append({"parameter": "n_obs", "coefficient": len(y),
                 "annualized": None, "t_stat": None, "p_value": None, "significant_5pct": None})
    summary_df = pd.DataFrame(rows).set_index("parameter")
    return res, summary_df


# ---------------------------------------------------------------------------
# Step 5: Rolling factor betas
# ---------------------------------------------------------------------------

def compute_rolling_betas(
    y: pd.Series,
    F: pd.DataFrame,
    window: int = 26,
) -> pd.DataFrame:
    """Rolling window-26 OLS beta for each factor (no constant)."""
    return pd.DataFrame(
        {col: _rolling_beta(y, F[col], window=window) for col in F.columns}
    )


# ---------------------------------------------------------------------------
# Step 6: Alpha decomposition
# ---------------------------------------------------------------------------

def compute_alpha_decomposition(
    y: pd.Series,
    F: pd.DataFrame,
    mf_res: sm.regression.linear_model.RegressionResultsWrapper,
) -> dict:
    """Decompose PRISM total return into factor contributions and residual alpha.

    Factor contribution_i = beta_i * E[factor_i] * 52  (annualised)
    Residual alpha        = model intercept * 52        (annualised)
    Factor-neutral rets   = prism - sum_i(beta_i * factor_i)
    """
    factor_contribs: dict[str, float] = {}
    fitted_factor_component = pd.Series(0.0, index=y.index)
    for col in F.columns:
        b = mf_res.params[col]
        factor_contribs[col] = float(b * F[col].mean() * 52)
        fitted_factor_component = fitted_factor_component.add(b * F[col], fill_value=0)

    alpha_ann = float(mf_res.params["const"] * 52)
    total_ann = float(y.mean() * 52)
    explained_ann = sum(factor_contribs.values())
    pct_explained = explained_ann / total_ann if abs(total_ann) > 1e-6 else float("nan")

    fn_rets = y - fitted_factor_component
    fn_sharpe = float(fn_rets.mean() / (fn_rets.std() + 1e-10) * np.sqrt(52))

    return {
        "total_ann_return": total_ann,
        "residual_alpha_ann": alpha_ann,
        "factor_contributions": factor_contribs,
        "explained_ann": explained_ann,
        "pct_explained_by_factors": pct_explained,
        "factor_neutral_sharpe": fn_sharpe,
        "factor_neutral_rets": fn_rets,
    }


# ---------------------------------------------------------------------------
# Step 7: Charts
# ---------------------------------------------------------------------------

def plot_all(
    y: pd.Series,
    F: pd.DataFrame,
    sf: pd.DataFrame,
    rolling_betas: pd.DataFrame,
    decomp: dict,
) -> None:
    """Generate and save the three factor attribution charts."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
    })

    # -- Chart 1: Factor regression scatter plots (2x3 grid, 5 factors) ----
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes_flat = axes.flatten()
    for idx, factor_name in enumerate(F.columns):
        ax = axes_flat[idx]
        x_vals = F[factor_name].values
        y_vals = y.values
        valid = ~(np.isnan(x_vals) | np.isnan(y_vals))
        ax.scatter(x_vals[valid], y_vals[valid], alpha=0.4, s=18,
                   color="steelblue", edgecolors="none")
        m, b_ = np.polyfit(x_vals[valid], y_vals[valid], 1)
        x_range = np.linspace(x_vals[valid].min(), x_vals[valid].max(), 100)
        ax.plot(x_range, m * x_range + b_, "r-", linewidth=1.5, alpha=0.8)
        row = sf.loc[factor_name]
        ax.set_title(
            f"{factor_name}\n"
            f"beta={row['beta']:.3f}  alpha_ann={row['alpha_annualized']:.2%}  "
            f"R2={row['r_squared']:.3f}  t_beta={row['t_beta']:.2f}",
            fontsize=8,
        )
        ax.set_xlabel(f"{factor_name} weekly return")
        ax.set_ylabel("PRISM weekly return")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    axes_flat[5].set_visible(False)
    fig.suptitle(
        "PRISM Weekly Returns vs Crypto Factors\n"
        "(Single-Factor OLS, Newey-West HAC SEs, maxlags=4)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    path1 = OUT_DIR / "factor_regressions.png"
    fig.savefig(path1, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path1}")

    # -- Chart 2: Rolling 26-week betas ------------------------------------
    factor_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, axes = plt.subplots(
        len(F.columns), 1, figsize=(12, 3 * len(F.columns)), sharex=True
    )
    for idx, (factor_name, col_color) in enumerate(zip(F.columns, factor_colors)):
        ax = axes[idx]
        rb = rolling_betas[factor_name].dropna()
        ax.plot(rb.index, rb.values, color=col_color, linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
        ax.fill_between(rb.index, rb.values, 0, alpha=0.12, color=col_color)
        ax.set_ylabel(f"beta ({factor_name})", fontsize=8)
        ax.set_title(
            f"Rolling 26-Week Beta: {factor_name}  "
            f"[mean={rb.mean():.3f}, std={rb.std():.3f}]",
            fontsize=9,
        )
    axes[-1].set_xlabel("Date")
    fig.suptitle(
        "PRISM Rolling Factor Betas (26-Week Window, No Constant)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    path2 = OUT_DIR / "rolling_betas.png"
    fig.savefig(path2, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path2}")

    # -- Chart 3: Alpha decomposition bar chart ----------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = list(decomp["factor_contributions"].keys()) + ["residual_alpha"]
    values = list(decomp["factor_contributions"].values()) + [decomp["residual_alpha_ann"]]
    bar_colors = [
        ("#2196F3" if v >= 0 else "#F44336") for v in values[:-1]
    ] + [("#4CAF50" if values[-1] >= 0 else "#F44336")]
    bars = ax.barh(labels, values, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(
        decomp["total_ann_return"], color="purple", linewidth=1.5,
        linestyle="--", label=f"Total return {decomp['total_ann_return']:+.2%}",
    )
    for bar, val in zip(bars, values):
        offset = 0.002 if val >= 0 else -0.002
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:+.2%}", ha=ha, va="center", fontsize=8,
        )
    ax.set_xlabel("Annualised return contribution")
    ax.set_title(
        f"PRISM Return Decomposition (Multi-Factor Model)\n"
        f"Total ann. return = {decomp['total_ann_return']:+.2%}  |  "
        f"Factor-neutral Sharpe = {decomp['factor_neutral_sharpe']:.3f}",
        fontsize=10,
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    path3 = OUT_DIR / "alpha_decomp.png"
    fig.savefig(path3, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path3}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:  # noqa: C901
    # -- 1. PRISM returns ---------------------------------------------------
    weekly_rets, fs = extract_prism_returns()
    gross_sharpe = float(weekly_rets.mean() / weekly_rets.std() * np.sqrt(52))
    print(f"  Gross annualised Sharpe: {gross_sharpe:.3f}")

    # -- 2. Factor returns --------------------------------------------------
    print("\nBuilding factor returns...")
    factors = build_factors(fs, weekly_rets.index)
    print(f"  Factors shape: {factors.shape}")
    print("\nFactor descriptive stats (weekly returns):")
    print(factors.describe().round(4).to_string())

    # Align to common index (inner join — drop any dates with any NaN)
    combined = pd.concat([weekly_rets.rename("prism"), factors], axis=1).dropna()
    y = combined["prism"]
    F = combined.drop(columns="prism")
    print(f"\n  Aligned observations: {len(y)} weeks")

    # -- 3. Single-factor regressions ---------------------------------------
    print("\n" + "=" * 65)
    print("SINGLE-FACTOR REGRESSION RESULTS (Newey-West HAC, maxlags=4)")
    print("=" * 65)
    sf = run_single_factor_regressions(y, F)
    print(sf.to_string())
    sf_path = OUT_DIR / "single_factor_summary.csv"
    sf.to_csv(sf_path)
    print(f"\n  Saved: {sf_path}")

    # -- 4. Multi-factor regression -----------------------------------------
    print("\n" + "=" * 65)
    print("MULTI-FACTOR REGRESSION RESULTS (All 5 factors, HAC SEs)")
    print("=" * 65)
    mf_res, mf_df = run_multi_factor_regression(y, F)
    print(mf_df.to_string())
    mf_path = OUT_DIR / "multi_factor_summary.csv"
    mf_df.to_csv(mf_path)
    print(f"\n  Saved: {mf_path}")

    # -- 5. Rolling betas ---------------------------------------------------
    print("\nComputing rolling 26-week factor betas...")
    rolling_betas = compute_rolling_betas(y, F, window=26)
    print(f"  Shape: {rolling_betas.shape}")
    print("\nRolling beta summary (mean +/- std across time):")
    rb_summary = pd.DataFrame({
        "mean_beta": rolling_betas.mean().round(4),
        "std_beta": rolling_betas.std().round(4),
        "min_beta": rolling_betas.min().round(4),
        "max_beta": rolling_betas.max().round(4),
    })
    print(rb_summary.to_string())

    # -- 6. Alpha decomposition ---------------------------------------------
    print("\n" + "=" * 65)
    print("ALPHA DECOMPOSITION")
    print("=" * 65)
    decomp = compute_alpha_decomposition(y, F, mf_res)
    print(f"  Total annualised return (IS):    {decomp['total_ann_return']:+.2%}")
    print(f"  Explained by factors (ann.):     {decomp['explained_ann']:+.2%}")
    print(f"  Residual alpha (ann.):           {decomp['residual_alpha_ann']:+.2%}")
    print(f"  % of return from factors:        {decomp['pct_explained_by_factors']:+.1%}")
    print(f"  Factor-neutral Sharpe:           {decomp['factor_neutral_sharpe']:.3f}")
    print(f"\n  Factor contributions (annualised):")
    for k, v in decomp["factor_contributions"].items():
        print(f"    {k:<15}: {v:+.4f}")
    fn_path = OUT_DIR / "factor_neutral_returns.csv"
    decomp["factor_neutral_rets"].rename("factor_neutral_return").to_frame().to_csv(fn_path)
    print(f"\n  Saved: {fn_path}")

    # -- 7. Charts ----------------------------------------------------------
    print("\nGenerating charts...")
    plot_all(y, F, sf, rolling_betas, decomp)

    # -- 8. Interpretation checklist ----------------------------------------
    print("\n" + "=" * 65)
    print("INTERPRETATION CHECKLIST")
    print("=" * 65)
    fn_sharpe = decomp["factor_neutral_sharpe"]
    shrinkage_pct = (gross_sharpe - fn_sharpe) / gross_sharpe * 100

    print(f"\n  1. Gross PRISM Sharpe:              {gross_sharpe:.3f}")
    print(f"     Factor-neutral Sharpe:            {fn_sharpe:.3f}")
    print(f"     Sharpe shrinkage from factors:    {shrinkage_pct:.1f}%")
    if fn_sharpe > 0.8:
        status = "Strong idiosyncratic alpha (FN-Sharpe > 0.8)"
    elif fn_sharpe > 0.4:
        status = "Moderate idiosyncratic alpha — some factor loading present"
    else:
        status = "WARNING: Most performance may be factor-explained"
    print(f"     STATUS: {status}")

    print(f"\n  2. % return explained by factors:   {decomp['pct_explained_by_factors']:+.1%}")
    if abs(decomp["pct_explained_by_factors"]) > 0.75:
        print("     WARNING: High factor attribution — check dominant factor")
    elif decomp["pct_explained_by_factors"] < 0.0:
        print("     NOTE: Negative attribution = PRISM moves against these factors")
    else:
        print("     STATUS: Moderate factor exposure")

    alpha_ann = decomp["residual_alpha_ann"]
    t_alpha = mf_res.tvalues["const"]
    p_alpha = mf_res.pvalues["const"]
    print(f"\n  3. Residual alpha (annualised):     {alpha_ann:+.2%}")
    print(f"     t-stat: {t_alpha:.3f}   p-value: {p_alpha:.4f}")
    if p_alpha < 0.05:
        print("     STATUS: Alpha statistically significant at 5% (factor-adjusted)")
    elif p_alpha < 0.10:
        print("     STATUS: Marginally significant (p<10%) — interpret with caution")
    else:
        print("     STATUS: Alpha NOT significant after factor adjustment")
        print("       (Common with ~190 weekly obs — statistical power is low)")
        print("       Primary overfitting tests remain CPCV and PBO.")

    print(f"\n  4. Rolling beta stability: see rolling_betas.png")
    print(f"     Stable = consistent factor exposure across time")
    print(f"     Drifting = regime-conditional loading (expected for PRISM)")

    print("\n  CAVEAT: IS analysis only. Factor exposures may differ OOS.")
    print("  Read alongside CPCV (100% positive, mean Sharpe 1.365) and PBO 0.250.")
    print("=" * 65)
    print(f"\nDone. All outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
