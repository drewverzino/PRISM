"""Portfolio-level dispersion diagnostics (Pass 1).

Localizes the cross-regime dispersion that fails PRISM's DSR / bootstrap-lower / WFCV-10
gates: transfer coefficient (signal vs construction), marginal contribution to risk (MCTR),
CPCV path-Sharpe variance vs regime composition, PnL decomposition, and the OLS
forecast->return assumption battery (Smirnov S2-S3).

DESCRIPTIVE. Functions accept an optional `factor_returns` argument reserved for the Pass-2
factor/idiosyncratic split; it is unused in Pass 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.covariance import LedoitWolf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from src.validation.ic_diagnostics import forward_returns


def transfer_coefficient(ic: float, n_assets: int, rebalances_per_year: float,
                         realized_ir: float, avg_corr_grid: tuple[float, ...] = (0.0, 0.3, 0.5)) -> dict:
    """Fundamental law IR = IC*sqrt(BR)*TC, solved for TC = IR_realized / (IC*sqrt(BR)).

    BR = N_eff * rebalances_per_year, N_eff = N / (1 + (N-1)*rho) (correlation haircut).
    Reported across an avg-corr grid; an order-of-magnitude signal-vs-construction
    diagnostic. Low TC -> alpha lost in construction; high TC + low IR -> weak signal.
    """
    rows = {}
    for rho in avg_corr_grid:
        n_eff = n_assets / (1.0 + (n_assets - 1) * rho)
        br = n_eff * rebalances_per_year
        ir_theo = ic * np.sqrt(br) if (ic > 0 and br > 0) else float("nan")
        tc = realized_ir / ir_theo if ir_theo > 1e-9 else float("nan")
        rows[f"rho={rho}"] = {"n_eff": float(n_eff), "breadth": float(br),
                              "ir_theoretical": float(ir_theo), "transfer_coef": float(tc)}
    return {"ic": float(ic), "realized_ir": float(realized_ir), "by_corr": rows}


def _ledoit_wolf_cov(returns_panel: pd.DataFrame, assets: list[str], lookback: int = 63) -> pd.DataFrame:
    """Ledoit-Wolf covariance over the last `lookback` complete rows for the given assets."""
    tail = returns_panel[assets].dropna(how="any").tail(lookback)
    lw = LedoitWolf().fit(tail.values)
    return pd.DataFrame(lw.covariance_, index=assets, columns=assets)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    """Marginal & component contribution to portfolio risk (Euler decomposition).

    sigma_p = sqrt(w'Σw); MCR_i = (Σw)_i/sigma_p; CTR_i = w_i*MCR_i; PCTR_i = CTR_i/sigma_p.
    Sum of CTR equals sigma_p (Euler identity).

    Caller contract: `weights` and `cov` must cover the same asset set. Assets present
    in `weights` but absent from `cov` are dropped, and the Euler decomposition is
    computed on the intersection (so a misaligned call yields an inconsistent sigma_p).
    """
    assets = [a for a in weights.index if a in cov.index]
    w = weights.loc[assets].values.astype(float)
    S = cov.loc[assets, assets].values
    var_p = float(w @ S @ w)
    sigma_p = np.sqrt(var_p) if var_p > 0 else 0.0
    mcr = (S @ w) / sigma_p if sigma_p > 1e-15 else np.zeros_like(w)
    ctr = w * mcr
    pctr = ctr / sigma_p if sigma_p > 1e-15 else np.zeros_like(w)
    return pd.DataFrame({"weight": w, "mcr": mcr, "ctr": ctr, "pctr": pctr}, index=assets)


def path_sharpe_regime_decomp(weekly_returns: pd.Series, rule_states: pd.Series,
                              n_groups: int = 6, k_test: int = 2,
                              purge: int = 1, embargo: int = 2) -> dict:
    """Regress the CPCV path Sharpes on each path's regime composition.

    Recovers each CPCV path's test-block dates via generate_cpcv_splits, computes the
    regime share (trending/choppy/stress) over those weeks, and regresses path Sharpe on
    the trending & stress shares (choppy = baseline) with an intercept. High R^2 => the
    path-Sharpe dispersion (std) is regime-driven.
    """
    from src.validation.cpcv import generate_cpcv_splits, _annualized_sharpe

    wk = weekly_returns.dropna()
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    # weekly regime = the daily rule-state as-of each week's date (ffill)
    weekly_state = states.reindex(states.index.union(wk.index)).ffill().bfill().reindex(wk.index)

    splits = generate_cpcv_splits(len(wk), n_groups=n_groups, k_test=k_test,
                                  purge=purge, embargo=embargo)
    path_sharpes, shares = [], []
    for _train_idx, test_idx in splits:
        seg = wk.iloc[test_idx]
        if len(seg) < 5:
            continue
        st = weekly_state.iloc[test_idx]
        path_sharpes.append(float(_annualized_sharpe(seg.values)))
        shares.append([float((st == c).mean()) for c in (0, 1, 2)])
    y = np.asarray(path_sharpes)
    S = np.asarray(shares)
    if len(y) < 4:
        return {"n_paths": int(len(y)), "path_sharpes": path_sharpes, "error": "too few paths"}
    X = sm.add_constant(S[:, [0, 2]])  # intercept + trending share + stress share
    res = sm.OLS(y, X).fit()
    return {
        "n_paths": int(len(y)),
        "path_sharpes": path_sharpes,
        "regime_shares": [list(s) for s in shares],
        "mean_path_sharpe": float(y.mean()),
        "std_path_sharpe": float(y.std(ddof=1)),
        "r2": float(res.rsquared),
        "coef_const": float(res.params[0]),
        "coef_trending_share": float(res.params[1]),
        "coef_stress_share": float(res.params[2]),
    }


def pnl_decomposition(daily_returns: pd.Series, turnover_per_rebal: pd.Series,
                      rule_states: pd.Series, periods_per_year: float = 365.0) -> dict:
    """PnL/turnover battery (Smirnov S3) + per-regime split.

    ``turnover_per_rebal`` is the pipeline's authoritative per-rebalance traded
    turnover (Σ|Δw| keyed by executed rebalance date, == the cost-charge basis).
    Win rate, avg win/loss, profit factor, annualized turnover (mean per-rebal
    turnover × rebalances/year), implied holding period, and per-regime mean/Sharpe.
    """
    r = daily_returns.dropna()
    wins, losses = r[r > 0], r[r < 0]
    win_rate = float((r > 0).mean())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    profit_factor = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")

    if turnover_per_rebal is not None and len(turnover_per_rebal) > 0:
        t = turnover_per_rebal.dropna()
        mean_turnover = float(t.mean()) if len(t) else 0.0
        n_rebals = int(len(t))
    else:
        mean_turnover, n_rebals = 0.0, 0
    span_years = max((r.index[-1] - r.index[0]).days / 365.0, 1e-9)
    ann_turnover = mean_turnover * (n_rebals / span_years)
    implied_hold_days = float(365.0 / ann_turnover) if ann_turnover > 1e-9 else float("inf")

    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    states = states.reindex(r.index).ffill()
    per_regime = {}
    for code, name in {0: "trending", 1: "choppy", 2: "stress"}.items():
        seg = r[states == code]
        if len(seg) >= 10:
            mu, sd = float(seg.mean()), float(seg.std(ddof=1))
            ann_sharpe = float(mu / sd * np.sqrt(periods_per_year)) if sd > 1e-12 else float("nan")
        else:
            ann_sharpe = float("nan")
        per_regime[name] = {"n": int(len(seg)), "total_logret": float(seg.sum()),
                            "ann_sharpe": ann_sharpe}
    return {"win_rate": win_rate, "avg_win": avg_win, "avg_loss": avg_loss,
            "profit_factor": profit_factor, "mean_turnover_per_rebal": mean_turnover,
            "annualized_turnover": float(ann_turnover), "implied_hold_days": implied_hold_days,
            "n_rebalances": n_rebals, "per_regime": per_regime}


def forecast_return_regression(net_forecast: pd.DataFrame, returns_panel: pd.DataFrame,
                               horizon: int = 7, rolling_window: int = 252) -> dict:
    """Pooled OLS of forward returns on net forecast + Smirnov OLS assumption battery.

    Stacks (date, asset) observations, fits y=fwd_return ~ x=net_forecast with HAC errors:
    R^2, beta, NW t-stat; rolling beta (coefficient stability across time); residual
    diagnostics — Jarque-Bera (normality), Breusch-Pagan (homoscedasticity),
    Ljung-Box & Durbin-Watson (serial correlation).
    """
    fwd = forward_returns(returns_panel, horizon)
    idx = net_forecast.index.intersection(fwd.index)
    cols = net_forecast.columns.intersection(fwd.columns)
    xf, yf = net_forecast.loc[idx, cols], fwd.loc[idx, cols]
    df = pd.DataFrame({"x": xf.values.ravel(), "y": yf.values.ravel()}).dropna()
    if len(df) < 50:
        return {"n": int(len(df)), "error": "insufficient observations"}
    X = sm.add_constant(df["x"].values)
    res = sm.OLS(df["y"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
    resid = res.resid
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    try:
        bp = het_breuschpagan(resid, X)
        bp_stat, bp_p = float(bp[0]), float(bp[1])
    except Exception:
        bp_stat, bp_p = float("nan"), float("nan")
    lb = acorr_ljungbox(resid, lags=[horizon], return_df=True)
    dw = float(durbin_watson(resid))

    dates = list(idx)
    betas: dict = {}
    step = max(rolling_window // 4, 1)
    for start in range(0, max(len(dates) - rolling_window + 1, 0), step):
        seg = dates[start:start + rolling_window]
        sx = net_forecast.loc[seg, cols].values.ravel()
        sy = fwd.loc[seg, cols].values.ravel()
        m = ~(np.isnan(sx) | np.isnan(sy))
        if m.sum() >= 50 and np.std(sx[m]) > 1e-12:
            betas[str(pd.Timestamp(seg[-1]).date())] = float(np.polyfit(sx[m], sy[m], 1)[0])
    beta_series = pd.Series(betas)
    return {
        "n": int(res.nobs), "r2": float(res.rsquared), "beta": float(res.params[1]),
        "t_beta_nw": float(res.tvalues[1]), "p_beta_nw": float(res.pvalues[1]),
        "jarque_bera_stat": float(jb_stat), "jarque_bera_p": float(jb_p),
        "resid_skew": float(skew), "resid_kurtosis": float(kurt),
        "breusch_pagan_stat": bp_stat, "breusch_pagan_p": bp_p,
        "ljung_box_stat": float(lb["lb_stat"].iloc[0]), "ljung_box_p": float(lb["lb_pvalue"].iloc[0]),
        "durbin_watson": dw, "rolling_beta": betas,
        "rolling_beta_std": float(beta_series.std(ddof=1)) if len(beta_series) > 1 else float("nan"),
    }
