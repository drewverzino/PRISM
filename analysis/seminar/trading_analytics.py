"""WS4 / Session-3 trading analytics — win/loss and turnover.

Two read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. WIN/LOSS STATISTICS on weekly SIMPLE returns.
   Overall and by regime (trending / choppy / stress):
     - Win rate: fraction of positive-return weeks
     - Avg win: mean return in positive weeks
     - Avg loss: mean return in negative weeks (signed, so negative)
     - Payoff ratio: avg_win / |avg_loss|
     - Profit factor: sum(positive) / |sum(negative)|
     - Expectancy: overall mean weekly return

2. TURNOVER and IMPLIED HOLDING PERIOD.
   From state.daily_weights (daily portfolio weights, dates × assets):
     - Annualised two-way turnover: Σ_t Σ_asset |w_t - w_{t-1}| / n_years
     - Annualised one-way turnover: two_way / 2
     - Implied average holding period in days: 365 / one_way
     - Implied holding period in weeks: holding_days / 7
   Also computed by regime (using the same weekly regime mapping as pnl_decomposition).

DISCIPLINE: causal, descriptive — no Sharpe-maximising sweeps.

References: Carver, *Systematic Trading*; PRISM `src/portfolio/`.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.seminar._common import (  # noqa: E402
    OUT, RULE, ann_sharpe, dominant_regime, load_state,
)
from src.config import DEFAULT_SYMBOLS  # noqa: E402

logging.basicConfig(level=logging.ERROR)

PPY = 52.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _win_loss_stats(weekly: pd.Series) -> dict:
    """Win/loss breakdown for a weekly SIMPLE return series."""
    r = weekly.dropna()
    wins = r[r > 0]
    losses = r[r < 0]
    n = len(r)
    win_rate = float(len(wins) / n) if n > 0 else float("nan")
    avg_win = float(wins.mean()) if len(wins) > 0 else float("nan")
    avg_loss = float(losses.mean()) if len(losses) > 0 else float("nan")  # signed (negative)
    payoff = float(avg_win / abs(avg_loss)) if (len(wins) > 0 and len(losses) > 0) else float("nan")
    profit_factor = float(wins.sum() / abs(losses.sum())) if (len(losses) > 0 and losses.sum() != 0) else float("nan")
    expectancy = float(r.mean()) if n > 0 else float("nan")
    return {
        "n_weeks": n,
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 6) if not np.isnan(avg_win) else float("nan"),
        "avg_loss": round(avg_loss, 6) if not np.isnan(avg_loss) else float("nan"),
        "payoff_ratio": round(payoff, 4) if not np.isnan(payoff) else float("nan"),
        "profit_factor": round(profit_factor, 4) if not np.isnan(profit_factor) else float("nan"),
        "expectancy": round(expectancy, 6) if not np.isnan(expectancy) else float("nan"),
    }


def _weekly_to_regime(weekly: pd.Series, dominant: pd.Series) -> pd.Series:
    """Map each weekly return to the dominant regime on the week's last day."""
    dom = dominant.sort_index()
    regimes = []
    for week_end in weekly.index:
        mask = dom.index <= week_end
        regimes.append(dom[mask].iloc[-1] if mask.any() else np.nan)
    return pd.Series(regimes, index=weekly.index)


def _turnover_from_weights(
    daily_weights: pd.DataFrame,
    n_years: float,
) -> dict:
    """Two-way, one-way, and implied holding period from daily_weights."""
    dw = daily_weights.fillna(0.0)
    delta = dw.diff().abs()                    # |w_t - w_{t-1}| per asset per day
    two_way_total = float(delta.sum().sum())   # aggregate across all dates and assets
    two_way_annual = two_way_total / n_years
    one_way_annual = two_way_annual / 2.0
    # Implied holding period: on average each unit of capital cycles once per
    # one-way turnover year.  hold_days = 365 / one_way; hold_weeks = hold_days / 7.
    hold_days = 365.0 / one_way_annual if one_way_annual > 0 else float("nan")
    hold_weeks = hold_days / 7.0 if not np.isnan(hold_days) else float("nan")
    return {
        "ann_two_way": round(two_way_annual, 3),
        "ann_one_way": round(one_way_annual, 3),
        "implied_hold_days": round(hold_days, 1) if not np.isnan(hold_days) else float("nan"),
        "implied_hold_weeks": round(hold_weeks, 1) if not np.isnan(hold_weeks) else float("nan"),
    }


def _turnover_by_regime(
    daily_weights: pd.DataFrame,
    dominant: pd.Series,
) -> dict[str, dict]:
    """Two-way annualised turnover split by dominant daily regime."""
    dom = dominant.reindex(daily_weights.index, method="ffill")
    out: dict[str, dict] = {}
    for reg in ["trending", "choppy", "stress"]:
        mask = dom == reg
        dw_sub = daily_weights.loc[mask].fillna(0.0)
        n_days = float(mask.sum())
        n_years = n_days / 365.0
        if n_years < 0.01:
            out[reg] = {"n_days": int(n_days), "ann_two_way": float("nan")}
            continue
        twoway = float(dw_sub.diff().abs().sum().sum())
        out[reg] = {
            "n_days": int(n_days),
            "ann_two_way": round(twoway / n_years, 3),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    state = load_state()

    weekly = state.weekly
    n_years = len(weekly) / PPY

    # ------------------------------------------------------------------
    # 1. Win/Loss
    # ------------------------------------------------------------------
    overall = _win_loss_stats(weekly)

    dom = dominant_regime(state.blended_posterior)
    weekly_regime = _weekly_to_regime(weekly, dom)

    by_regime_wl: dict[str, dict] = {}
    for reg in ["trending", "choppy", "stress"]:
        sub = weekly[weekly_regime == reg].dropna()
        by_regime_wl[reg] = _win_loss_stats(sub)

    print("\nWin/Loss — overall:")
    print(f"  n={overall['n_weeks']}  win_rate={overall['win_rate']:.1%}  "
          f"avg_win={overall['avg_win']:+.4f}  avg_loss={overall['avg_loss']:+.4f}  "
          f"payoff={overall['payoff_ratio']:.3f}  profit_factor={overall['profit_factor']:.3f}  "
          f"expectancy={overall['expectancy']:+.5f}")

    print("\nWin/Loss — by regime:")
    for reg, v in by_regime_wl.items():
        print(f"  {reg:10s}: n={v['n_weeks']:3d}  win_rate={v['win_rate']:.1%}  "
              f"payoff={v['payoff_ratio']:.3f}  profit_factor={v['profit_factor']:.3f}")

    # ------------------------------------------------------------------
    # 2. Turnover
    # ------------------------------------------------------------------
    turn = _turnover_from_weights(state.daily_weights, n_years)
    turn_by_regime = _turnover_by_regime(state.daily_weights, dom)

    print("\nTurnover:")
    print(f"  ann two-way:        {turn['ann_two_way']:.2f}×")
    print(f"  ann one-way:        {turn['ann_one_way']:.2f}×")
    print(f"  implied hold days:  {turn['implied_hold_days']:.1f} d")
    print(f"  implied hold weeks: {turn['implied_hold_weeks']:.1f} wk")

    print("\nTurnover — by regime (ann two-way):")
    for reg, v in turn_by_regime.items():
        print(f"  {reg:10s}: n_days={v['n_days']:4d}  "
              f"ann_two_way={v.get('ann_two_way', float('nan')):.2f}×")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = (
        f"Overall win rate {overall['win_rate']:.1%}, payoff ratio {overall['payoff_ratio']:.3f}, "
        f"profit factor {overall['profit_factor']:.3f}, expectancy {overall['expectancy']:+.5f}/wk. "
        f"Annualised two-way turnover {turn['ann_two_way']:.1f}× "
        f"→ implied holding period {turn['implied_hold_weeks']:.1f} weeks."
    )
    print(f"\nSummary: {summary}")

    # ------------------------------------------------------------------
    # Write JSON
    # ------------------------------------------------------------------
    result = {
        "win_loss": {
            "overall": overall,
            "by_regime": by_regime_wl,
        },
        "turnover": {
            **turn,
            "by_regime": turn_by_regime,
        },
        "summary": summary,
    }

    out_path = OUT / "trading_analytics.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
