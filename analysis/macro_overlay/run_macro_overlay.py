"""Macro-sleeve overlay experiment.

Does adding four uncorrelated macro sleeves (equities/gold/commodities/dollar, TF +
equity-only carry) to PRISM's crypto return stream clear the two failing gates
(bootstrap-lower >= 0.4, DSR pass)?  Mechanism: cross-sleeve diversification shrinks the
CPCV path dispersion (cpcv_std) and lifts the Sharpe distribution's left tail.

Pre-registered design (params FROZEN): docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md

Run: uv run python analysis/macro_overlay/run_macro_overlay.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repo root importable when run as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.fetchers.macro import (
    MACRO_ETFS,
    load_close,
    load_dividends,
    load_tbill_3m,
)
from src.data.store import DataStore
from src.macro.combiner import (
    combine_crypto_tilt,
    combine_equal_risk,
    combine_inverse_vol,
)
from src.macro.sleeves import (
    build_sleeve_weekly_returns,
    compute_equity_carry_signal,
    compute_tf_signal,
    to_weekly_close,
    trailing_dividend_yield,
)
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.cpcv import run_cpcv
from src.validation.dsr import deflated_sharpe_ratio

logger = logging.getLogger(__name__)

COST_BPS = {"SPY": 5.0, "GLD": 5.0, "DBC": 5.0, "UUP": 10.0}  # spec §7
TARGET_WEEKLY_VOL = 0.10 / np.sqrt(52)
# DSR deflation must use the *cumulative* project trial count, not 1 — otherwise the
# deflation term is zero and DSR passes trivially. The audit established ~147 prior trials
# (S31); the macro overlay adds 1 pre-registered config. Use 147 so the combined strategy
# is judged against the same hurdle the audit applied to PRISM-alone.
N_TRIALS = 147
WINDOW_START = "2019-11-01"
WINDOW_END = "2026-06-30"


def _crypto_weekly_returns() -> pd.Series:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, DEFAULT_SYMBOLS, WINDOW_START, WINDOW_END)
    result = run_v4_pipeline(fs, DEFAULT_SYMBOLS)
    s = result.weekly_returns.copy()
    s.index = pd.to_datetime(s.index)
    return s.sort_index().rename("crypto")


def _macro_sleeve_returns(weekly_index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Build each macro sleeve on its own W-FRI clock, then align to the crypto weekly
    index via asof-backward (use the macro week ending on/before each crypto date)."""
    tbill = load_tbill_3m()
    sleeves: dict[str, pd.Series] = {}
    for sym in MACRO_ETFS:
        close = load_close(sym)
        wclose = to_weekly_close(close)
        tf_w = compute_tf_signal(close).reindex(wclose.index, method="ffill")
        if sym == "SPY":
            dy = trailing_dividend_yield(close, load_dividends(sym))
            dy_w = dy.reindex(wclose.index, method="ffill")
            tb_w = tbill.reindex(wclose.index, method="ffill")
            carry_w = compute_equity_carry_signal(dy_w, tb_w, z_window_weeks=104)
            signal_w = 0.5 * tf_w + 0.5 * carry_w.reindex(wclose.index).fillna(0.0)
        else:
            signal_w = tf_w
        sleeve = build_sleeve_weekly_returns(wclose, signal_w, COST_BPS[sym])
        # asof-backward alignment to the crypto weekly index (no lookahead): for each
        # crypto date take the macro weekly return ending on/before it.
        aligned = sleeve.reindex(pd.DatetimeIndex(weekly_index), method="ffill")
        sleeves[sym] = aligned.rename(sym)
    return sleeves


def _metrics(returns: pd.Series, label: str) -> dict:
    r = returns.dropna()
    n = len(r)
    ann = float(r.mean() / r.std() * np.sqrt(52)) if r.std() > 0 else 0.0
    cpcv = run_cpcv(r)
    boot = sharpe_bootstrap_ci(r)
    dsr = deflated_sharpe_ratio(
        ann, n_trials=N_TRIALS, n_obs=n, sharpe_std=cpcv["std_sharpe"]
    )
    return {
        "label": label,
        "n": n,
        "sharpe": round(ann, 3),
        "cpcv_mean": round(cpcv["mean_sharpe"], 3),
        "cpcv_std": round(cpcv["std_sharpe"], 3),
        "cpcv_pos": f'{cpcv["positive_paths"]}/{cpcv["total_paths"]}',
        "boot_lo": round(boot["ci_lower"], 3),
        "boot_hi": round(boot["ci_upper"], 3),
        "dsr_p": round(dsr["p_value"], 3),
        "dsr_pass": dsr["passed"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("running crypto PRISM pipeline...")
    crypto = _crypto_weekly_returns()
    logger.info("crypto weekly returns: n=%d  %s..%s", len(crypto),
                crypto.index.min().date(), crypto.index.max().date())

    macro = _macro_sleeve_returns(crypto.index)
    all_sleeves = {"crypto": crypto, **macro}

    combined_eq = combine_equal_risk(all_sleeves, TARGET_WEEKLY_VOL)
    combined_iv = combine_inverse_vol(all_sleeves)
    combined_tilt = combine_crypto_tilt(crypto, macro, TARGET_WEEKLY_VOL, crypto_risk_frac=0.5)

    rows = [
        _metrics(crypto, "PRISM-alone (crypto)"),
        _metrics(combined_eq, "Combined: equal-risk (HEADLINE)"),
        _metrics(combined_iv, "Combined: inverse-vol (robust)"),
        _metrics(combined_tilt, "Combined: crypto-tilt 50/50 (robust)"),
    ]
    df = pd.DataFrame(rows).set_index("label")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n=== Macro-sleeve overlay: before/after (window %s..%s, weekly) ===\n"
          % (WINDOW_START, WINDOW_END))
    print(df.to_string())

    print("\n=== Per-sleeve diagnostics (standalone Sharpe + corr w/ crypto) ===")
    for k, v in all_sleeves.items():
        vv = v.dropna()
        sh = vv.mean() / vv.std() * np.sqrt(52) if vv.std() > 0 else 0.0
        corr = 1.0 if k == "crypto" else float(vv.corr(crypto.reindex(vv.index)))
        print(f"  {k:8s} sharpe={sh:6.2f}  corr_crypto={corr:6.2f}  n={len(vv)}")


if __name__ == "__main__":
    main()
