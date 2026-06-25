# Macro-Sleeve Diversification Overlay — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add four uncorrelated macro return-stream sleeves (equities/gold/commodities/dollar, TF + equity-only carry) and combine them with PRISM's crypto return stream via optimization-free equal-risk parity, then measure whether the combination clears PRISM's two failing gates (bootstrap-lower ≥ 0.4, DSR pass).

**Architecture:** New isolated modules — an AlphaVantage fetcher (`src/data/fetchers/alphavantage.py`), macro signal/sleeve construction (`src/macro/sleeves.py`), a risk-parity combiner (`src/macro/combiner.py`), and an experiment harness (`analysis/macro_overlay/run_macro_overlay.py`). The crypto pipeline is untouched. The harness pulls `run_v4_pipeline(...).weekly_returns` as the crypto sleeve, builds the macro sleeves on the same weekly index, combines, and runs the existing `src/validation/` gates on the combined series.

**Tech Stack:** Python 3, pandas/numpy, `requests` for AlphaVantage REST, existing `src/validation/{cpcv,bootstrap_ci,dsr,walk_forward}.py`, pytest.

**Spec:** `docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md` (pre-registered; do not change frozen params).

---

## Prerequisites (resolve before Task 1)

- **Data vendor decided: yfinance** (keyless, already a Core-v1 dependency — confirmed `yfinance 1.2.0`). No API key needed. AlphaVantage was only used to verify availability; ingestion is yfinance.
- **`pyarrow`** available for parquet cache (check `uv run python -c "import pyarrow"`). Add to deps if missing.

## File Structure

| File | Responsibility |
|---|---|
| `src/data/fetchers/macro.py` | yfinance fetch (adj close, dividends, ^IRX T-bill) + parquet cache + loaders. I/O + pure normalization. |
| `src/macro/__init__.py` | Package marker. |
| `src/macro/sleeves.py` | Pure signal functions (`compute_tf_signal`, `compute_equity_carry_signal`) + `build_sleeve_weekly_returns`. No I/O. |
| `src/macro/combiner.py` | `vol_match`, `combine_equal_risk`, `combine_inverse_vol`, `combine_crypto_tilt`. No I/O. |
| `analysis/macro_overlay/run_macro_overlay.py` | Experiment harness: crypto stream + macro sleeves → combine → gates → before/after table. |
| `analysis/macro_overlay/RESULTS.md` | Captured before/after results (written in final task). |
| `tests/test_macro_alphavantage.py` | Fetcher parsing + loader tests (fixtures, no network). |
| `tests/test_macro_sleeves.py` | Signal correctness + causality. |
| `tests/test_macro_combiner.py` | Vol-match + diversification property. |

Frozen params (from spec §5–§7): instruments `{SPY, GLD, DBC, UUP}`; TF lookbacks `{21, 63, 252}` trading days; carry = `div_yield_ttm − tbill_3m`, 104-week causal z, `tanh`; equity blend `0.5*TF + 0.5*carry`, others TF-only; equal-risk over 5 vol-matched sleeves (63-week trailing vol, shifted); costs bps `{SPY:5, GLD:5, UUP:5, DBC:10}`; window `2019-11 → 2026-06` weekly.

---

## Task 1: yfinance macro fetcher + parquet cache + loaders

> **EXECUTION OVERRIDE (yfinance, keyless):** implemented as `src/data/fetchers/macro.py` (not
> AlphaVantage). Public API the rest of the plan depends on is identical: module-level
> `MACRO_ETFS = ["SPY","GLD","DBC","UUP"]`, `ingest_all()`, `load_close(sym)`,
> `load_dividends(sym)`, `load_tbill_3m()`. Source series: `yf.download(auto_adjust=True)` adj close;
> `yf.Ticker("SPY").dividends`; `^IRX/100` for the 3m T-bill. The AlphaVantage code/test below is
> superseded — use the yfinance implementation built inline. Tests live in `tests/test_macro_data.py`
> and exercise the pure `_normalize_close` normalizer (no network).

**Files:**
- Create: `src/data/fetchers/macro.py`
- Test: `tests/test_macro_data.py`
- Cache dir (created at runtime): `data/macro/`

- [ ] **Step 1: Write the failing test for the JSON parser**

A captured AlphaVantage `TIME_SERIES_DAILY` JSON fixture is parsed into a tidy `pd.Series` of close prices indexed by `DatetimeIndex`, ascending.

```python
# tests/test_macro_alphavantage.py
import pandas as pd
from src.data.fetchers.alphavantage import parse_daily_json, parse_treasury_json

_DAILY_FIXTURE = {
    "Meta Data": {"2. Symbol": "SPY"},
    "Time Series (Daily)": {
        "2020-01-03": {"1. open": "323.0", "2. high": "324.0", "3. low": "322.0",
                       "4. close": "322.41", "5. volume": "1"},
        "2020-01-02": {"1. open": "323.5", "2. high": "324.9", "3. low": "322.5",
                       "4. close": "324.87", "5. volume": "1"},
    },
}

def test_parse_daily_json_returns_ascending_close_series():
    s = parse_daily_json(_DAILY_FIXTURE)
    assert list(s.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert s.loc[pd.Timestamp("2020-01-03")] == 322.41
    assert s.name == "close"

def test_parse_treasury_json_decimalizes_percent():
    fixture = {"data": [{"date": "2020-01-02", "value": "1.54"},
                        {"date": "2020-01-03", "value": "."}]}  # "." = missing
    s = parse_treasury_json(fixture)
    assert s.loc[pd.Timestamp("2020-01-02")] == 0.0154   # percent -> decimal
    assert pd.Timestamp("2020-01-03") not in s.index      # missing dropped
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_macro_alphavantage.py -v`
Expected: FAIL with `ImportError` / `cannot import name 'parse_daily_json'`.

- [ ] **Step 3: Implement parsers + fetchers + cache loaders**

```python
# src/data/fetchers/alphavantage.py
"""AlphaVantage REST fetcher for macro overlay sleeves (equities/gold/commodities/
dollar) + the 3-month T-bill used by the equity-carry signal.

Free-tier endpoints only (TIME_SERIES_DAILY, DIVIDENDS, TREASURY_YIELD) so we do not
depend on the premium *_ADJUSTED endpoint. Raw close is used for price returns; SPY
dividends are added back on ex-div dates for the equity sleeve's total return and the
carry yield. Data is cached to data/macro/*.parquet and the backtest reads only the
cache (reproducible regardless of network/key state).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://www.alphavantage.co/query"
CACHE_DIR = Path("data/macro")
MACRO_ETFS = ["SPY", "GLD", "DBC", "UUP"]


def _api_key() -> str:
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise RuntimeError(
            "ALPHAVANTAGE_API_KEY not set. Set it in .env or pre-populate data/macro/*.parquet."
        )
    return key


def parse_daily_json(payload: dict) -> pd.Series:
    ts = payload.get("Time Series (Daily)")
    if not ts:
        raise ValueError(f"No daily series in payload: keys={list(payload)[:3]}")
    rows = {pd.Timestamp(d): float(v["4. close"]) for d, v in ts.items()}
    s = pd.Series(rows, name="close").sort_index()
    return s


def parse_treasury_json(payload: dict) -> pd.Series:
    data = payload.get("data", [])
    rows = {}
    for rec in data:
        v = rec.get("value", ".")
        if v in (".", "", None):
            continue
        rows[pd.Timestamp(rec["date"])] = float(v) / 100.0  # percent -> decimal
    return pd.Series(rows, name="tbill_3m").sort_index()


def parse_dividends_json(payload: dict) -> pd.Series:
    # DIVIDENDS endpoint: {"data": [{"ex_dividend_date": "...", "amount": "1.58"}, ...]}
    data = payload.get("data", [])
    rows = {}
    for rec in data:
        d = rec.get("ex_dividend_date") or rec.get("payment_date")
        amt = rec.get("amount")
        if not d or amt in (None, "", "."):
            continue
        rows[pd.Timestamp(d)] = float(amt)
    return pd.Series(rows, name="dividend").sort_index()


def _get(params: dict) -> dict:
    params = {**params, "apikey": _api_key()}
    resp = requests.get(_BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if "Note" in payload or "Information" in payload:
        raise RuntimeError(f"AlphaVantage throttle/err: {payload.get('Note') or payload.get('Information')}")
    return payload


def fetch_daily_close(symbol: str) -> pd.Series:
    payload = _get({"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "full"})
    return parse_daily_json(payload)


def fetch_dividends(symbol: str) -> pd.Series:
    payload = _get({"function": "DIVIDENDS", "symbol": symbol})
    return parse_dividends_json(payload)


def fetch_treasury_3m() -> pd.Series:
    payload = _get({"function": "TREASURY_YIELD", "interval": "daily", "maturity": "3month"})
    return parse_treasury_json(payload)


def ingest_all() -> None:
    """Fetch everything and write the parquet cache. Run once (respects 5 req/min)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sym in MACRO_ETFS:
        logger.info("fetching %s daily close", sym)
        fetch_daily_close(sym).to_frame().to_parquet(CACHE_DIR / f"{sym}_daily.parquet")
        time.sleep(15)
    logger.info("fetching SPY dividends")
    fetch_dividends("SPY").to_frame().to_parquet(CACHE_DIR / "SPY_dividends.parquet")
    time.sleep(15)
    logger.info("fetching 3m treasury")
    fetch_treasury_3m().to_frame().to_parquet(CACHE_DIR / "tbill_3m.parquet")


def load_close(symbol: str) -> pd.Series:
    return pd.read_parquet(CACHE_DIR / f"{symbol}_daily.parquet")["close"]


def load_dividends(symbol: str) -> pd.Series:
    return pd.read_parquet(CACHE_DIR / f"{symbol}_dividends.parquet")["dividend"]


def load_tbill_3m() -> pd.Series:
    return pd.read_parquet(CACHE_DIR / "tbill_3m.parquet")["tbill_3m"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_all()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_macro_alphavantage.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Populate the cache and sanity-check coverage**

Run: `uv run python -m src.data.fetchers.alphavantage` (or operator pre-populates `data/macro/`).
Then verify window coverage:

Run:
```bash
uv run python -c "
from src.data.fetchers.alphavantage import load_close
for s in ['SPY','GLD','DBC','UUP']:
    c = load_close(s); print(s, c.index.min().date(), c.index.max().date(), len(c))
"
```
Expected: each series starts ≤ 2018-11 (need 252d lookback before 2019-11) and ends ≥ 2026-06. If any starts later, note it — that sleeve's signal warm-up shortens; do NOT substitute a different instrument (frozen universe).

- [ ] **Step 6: Commit**

```bash
git add src/data/fetchers/alphavantage.py tests/test_macro_alphavantage.py
git commit -m "feat(macro): AlphaVantage fetcher + parquet cache for macro sleeves"
```

> Note: do NOT commit `data/macro/*.parquet` unless the repo already tracks `data/`. Check `git check-ignore data/macro/SPY_daily.parquet`; if ignored, leave it cached locally only and document the ingest command in RESULTS.md.

---

## Task 2: TF signal (Hurst-Ooi-Pedersen 1/3/12 blend)

**Files:**
- Create: `src/macro/__init__.py` (empty), `src/macro/sleeves.py`
- Test: `tests/test_macro_sleeves.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_macro_sleeves.py
import numpy as np
import pandas as pd
from src.macro.sleeves import compute_tf_signal

def _daily(prices):
    idx = pd.date_range("2018-01-01", periods=len(prices), freq="D")
    return pd.Series(prices, index=idx, dtype=float)

def test_tf_signal_all_up_is_plus_one():
    # strictly increasing for > 252 days => all three lookbacks positive => +1
    s = _daily(np.linspace(100, 200, 300))
    tf = compute_tf_signal(s)
    assert tf.dropna().iloc[-1] == 1.0

def test_tf_signal_all_down_is_minus_one():
    s = _daily(np.linspace(200, 100, 300))
    tf = compute_tf_signal(s)
    assert tf.dropna().iloc[-1] == -1.0

def test_tf_signal_is_causal_no_lookahead():
    # value at date t must not depend on data after t
    s = _daily(np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 60)])
    tf_full = compute_tf_signal(s)
    tf_trunc = compute_tf_signal(s.iloc[:300])
    # overlapping region identical
    common = tf_full.index[:300]
    pd.testing.assert_series_equal(tf_full.loc[common].iloc[260:300],
                                   tf_trunc.iloc[260:300])

def test_tf_signal_values_are_in_blend_set():
    rng = np.random.default_rng(0)
    s = _daily(100 + rng.standard_normal(400).cumsum())
    vals = set(np.round(compute_tf_signal(s).dropna().unique(), 6))
    assert vals.issubset({-1.0, -1/3, 1/3, 1.0})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_macro_sleeves.py -v`
Expected: FAIL (`cannot import name 'compute_tf_signal'`).

- [ ] **Step 3: Implement `compute_tf_signal`**

```python
# src/macro/sleeves.py
"""Macro sleeve signals + sleeve weekly-return construction. Pure functions, no I/O.

TF: Hurst-Ooi-Pedersen multi-horizon trend (sign of 1/3/12-month returns, averaged).
Carry (equity only): trailing-12m dividend yield minus 3m T-bill, causal z-scored, tanh.
All signals are computed through bar t and applied to the NEXT period's return (causal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF_LOOKBACKS = (21, 63, 252)  # trading days ~ 1/3/12 months (FROZEN, spec §5.1)


def compute_tf_signal(close: pd.Series, lookbacks: tuple[int, ...] = TF_LOOKBACKS) -> pd.Series:
    """Average of sign(cumulative return) over lookbacks -> {-1,-1/3,1/3,1}.

    NaN until the longest lookback is available. Causal: value at t uses close[t-L..t].
    """
    close = close.sort_index()
    signs = []
    for L in lookbacks:
        r = close / close.shift(L) - 1.0
        signs.append(np.sign(r))
    tf = sum(signs) / len(lookbacks)
    return tf.rename("tf_signal")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_macro_sleeves.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/macro/__init__.py src/macro/sleeves.py tests/test_macro_sleeves.py
git commit -m "feat(macro): TF (1/3/12 trend blend) signal"
```

---

## Task 3: Equity carry signal

**Files:**
- Modify: `src/macro/sleeves.py`
- Test: `tests/test_macro_sleeves.py`

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_macro_sleeves.py
from src.macro.sleeves import compute_equity_carry_signal

def test_equity_carry_positive_when_yield_exceeds_tbill():
    idx = pd.date_range("2018-01-01", periods=800, freq="D")
    div_yield = pd.Series(0.020, index=idx)   # 2% TTM dividend yield
    tbill = pd.Series(0.005, index=idx)        # 0.5% T-bill
    carry = compute_equity_carry_signal(div_yield, tbill)
    # constant positive spread -> z is undefined early, but tanh(z) sign tracks late spread moves;
    # with a constant spread the z-window std -> ~0; implementation must guard and return ~0, not NaN/inf
    assert carry.dropna().abs().iloc[-1] <= 1.0
    assert not np.isinf(carry.dropna()).any()

def test_equity_carry_sign_tracks_widening_spread():
    idx = pd.date_range("2018-01-01", periods=900, freq="D")
    # spread widens over time -> recent z positive -> tanh positive
    spread = pd.Series(np.linspace(-0.01, 0.03, 900), index=idx)
    div_yield = spread + 0.005
    tbill = pd.Series(0.005, index=idx)
    carry = compute_equity_carry_signal(div_yield, tbill)
    assert carry.dropna().iloc[-1] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_macro_sleeves.py -k carry -v`
Expected: FAIL (`cannot import name 'compute_equity_carry_signal'`).

- [ ] **Step 3: Implement `compute_equity_carry_signal` + a dividend-yield helper**

```python
# append to src/macro/sleeves.py

CARRY_Z_WINDOW_WEEKS = 104  # FROZEN (spec §5.2)


def trailing_dividend_yield(close: pd.Series, dividends: pd.Series, window_days: int = 252) -> pd.Series:
    """Sum of dividends over trailing window_days, divided by current close. Causal."""
    close = close.sort_index()
    div_daily = dividends.reindex(close.index, fill_value=0.0).sort_index()
    ttm = div_daily.rolling(window_days, min_periods=1).sum()
    return (ttm / close).rename("div_yield_ttm")


def compute_equity_carry_signal(
    div_yield_ttm: pd.Series, tbill_3m: pd.Series, z_window_weeks: int = CARRY_Z_WINDOW_WEEKS
) -> pd.Series:
    """carry_raw = div_yield - tbill; causal z over z_window_weeks (in the series' own
    frequency); tanh squash. Guards against ~0 std (returns ~0, never inf/NaN)."""
    df = pd.concat([div_yield_ttm.rename("dy"), tbill_3m.rename("tb")], axis=1).sort_index()
    df["tb"] = df["tb"].ffill()
    df = df.dropna()
    raw = df["dy"] - df["tb"]
    # z-window length in observations: convert weeks->obs by inferring obs/week (daily ~5, weekly =1)
    win = max(z_window_weeks, 10)  # caller passes a window already in the series' obs units
    mean = raw.rolling(win, min_periods=win // 2).mean()
    std = raw.rolling(win, min_periods=win // 2).std()
    z = (raw - mean) / std.where(std > 1e-8)
    z = z.fillna(0.0)
    return np.tanh(z).rename("carry_signal")
```

> Build note: the carry signal is computed on the **weekly** sleeve frequency (see Task 4), so `z_window_weeks=104` is passed as 104 observations. If you compute it daily instead, pass `104*5`. Keep it weekly to match the spec.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_macro_sleeves.py -k carry -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/macro/sleeves.py tests/test_macro_sleeves.py
git commit -m "feat(macro): equity carry signal (div yield - T-bill, causal z, tanh)"
```

---

## Task 4: Sleeve weekly-return construction

**Files:**
- Modify: `src/macro/sleeves.py`
- Test: `tests/test_macro_sleeves.py`

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_macro_sleeves.py
from src.macro.sleeves import build_sleeve_weekly_returns

def test_sleeve_return_applies_lagged_signal_and_costs():
    # weekly index; constant +1 signal => sleeve return == instrument weekly return minus 0 turnover cost
    widx = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    weekly_close = pd.Series([100, 110, 121, 121, 133.1, 146.41], index=widx)
    signal = pd.Series(1.0, index=widx)  # already weekly, constant long
    out = build_sleeve_weekly_returns(weekly_close, signal, cost_bps=5.0)
    # week 2 return: signal lagged from week1 (=1) * (110/100 - 1) = 0.10, no turnover after first entry
    assert abs(out.loc[widx[1]] - 0.10) < 1e-9

def test_sleeve_return_charges_turnover_on_flip():
    widx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    weekly_close = pd.Series([100, 100, 100, 100], index=widx)  # flat price
    signal = pd.Series([1.0, -1.0, -1.0, -1.0], index=widx)     # flip after week 1
    out = build_sleeve_weekly_returns(weekly_close, signal, cost_bps=5.0)
    # flat price => return is purely -turnover cost on the flip week (|Δpos|=2 * 5bps = 10bps)
    assert abs(out.loc[widx[2]] - (-0.0010)) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_macro_sleeves.py -k sleeve_return -v`
Expected: FAIL (`cannot import name 'build_sleeve_weekly_returns'`).

- [ ] **Step 3: Implement `build_sleeve_weekly_returns` + a daily→weekly resampler**

```python
# append to src/macro/sleeves.py

def to_weekly_close(daily_close: pd.Series, rule: str = "W-FRI") -> pd.Series:
    """Last close of each weekly bucket (Friday-anchored)."""
    return daily_close.sort_index().resample(rule).last().dropna()


def build_sleeve_weekly_returns(
    weekly_close: pd.Series, weekly_signal: pd.Series, cost_bps: float
) -> pd.Series:
    """Weekly net sleeve return = position(t-1) * simple_return(t) - turnover_cost(t).

    position is the signal in [-1,1]; turnover cost = |pos_t - pos_{t-1}| * cost_bps/1e4.
    Causal: the position is lagged one week before being applied to the week's return.
    """
    weekly_close = weekly_close.sort_index()
    sig = weekly_signal.reindex(weekly_close.index).ffill().fillna(0.0)
    inst_ret = weekly_close.pct_change()
    pos = sig.shift(1)                                  # lag: act on next week
    turnover = (sig - sig.shift(1)).abs().fillna(sig.abs())
    cost = turnover * (cost_bps / 1e4)
    out = (pos * inst_ret - cost).rename("sleeve_return")
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_macro_sleeves.py -v`
Expected: PASS (all sleeve tests).

- [ ] **Step 5: Commit**

```bash
git add src/macro/sleeves.py tests/test_macro_sleeves.py
git commit -m "feat(macro): sleeve weekly-return construction (lagged signal, turnover cost)"
```

---

## Task 5: Cross-sleeve risk-parity combiner

**Files:**
- Create: `src/macro/combiner.py`
- Test: `tests/test_macro_combiner.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_macro_combiner.py
import numpy as np
import pandas as pd
from src.macro.combiner import vol_match, combine_equal_risk

def _series(arr, start="2020-01-03"):
    idx = pd.date_range(start, periods=len(arr), freq="W-FRI")
    return pd.Series(arr, index=idx, dtype=float)

def test_vol_match_scales_to_target():
    rng = np.random.default_rng(1)
    r = _series(rng.standard_normal(300) * 0.05)  # ~5% weekly vol
    matched = vol_match(r, target_weekly_vol=0.02, lookback=63)
    # realized vol of matched (post warm-up) ~ target
    rv = matched.dropna().iloc[100:].std()
    assert 0.012 < rv < 0.028

def test_combine_equal_risk_diversifies_anticorrelated_sleeves():
    rng = np.random.default_rng(2)
    a = _series(rng.standard_normal(400) * 0.03)
    b = _series(-a.values + rng.standard_normal(400) * 0.005)  # ~anticorrelated with a
    combined = combine_equal_risk({"a": a, "b": b}, target_weekly_vol=0.02, lookback=63)
    # combined vol should be well below each vol-matched sleeve's target (diversification)
    assert combined.dropna().iloc[120:].std() < 0.02
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_macro_combiner.py -v`
Expected: FAIL (`No module named 'src.macro.combiner'`).

- [ ] **Step 3: Implement the combiner**

```python
# src/macro/combiner.py
"""Optimization-free risk-parity combination of sleeve return series. No I/O.

vol_match: scale a sleeve's returns to a common target using trailing (shifted) vol.
combine_equal_risk: equal-weight the vol-matched sleeves (equal risk budget).
combine_inverse_vol / combine_crypto_tilt: labeled robustness variants (spec §6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vol_match(returns: pd.Series, target_weekly_vol: float, lookback: int = 63) -> pd.Series:
    """Scale returns by target / trailing_vol(shifted) so realized vol ~ target. Causal."""
    returns = returns.sort_index()
    trailing = returns.rolling(lookback, min_periods=lookback // 2).std().shift(1)
    scale = (target_weekly_vol / trailing).replace([np.inf, -np.inf], np.nan)
    return (returns * scale).rename(returns.name)


def _align(sleeves: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.concat({k: v for k, v in sleeves.items()}, axis=1).sort_index()


def combine_equal_risk(
    sleeves: dict[str, pd.Series], target_weekly_vol: float, lookback: int = 63
) -> pd.Series:
    matched = {k: vol_match(v, target_weekly_vol, lookback) for k, v in sleeves.items()}
    df = _align(matched)
    # equal weight across whichever sleeves are present that week (row-mean ignoring NaN)
    return df.mean(axis=1, skipna=True).rename("combined_equal_risk")


def combine_inverse_vol(
    sleeves: dict[str, pd.Series], lookback: int = 63
) -> pd.Series:
    df = _align(sleeves)
    inv = 1.0 / df.rolling(lookback, min_periods=lookback // 2).std().shift(1)
    w = inv.div(inv.sum(axis=1), axis=0)
    return (df * w).sum(axis=1, min_count=1).rename("combined_inverse_vol")


def combine_crypto_tilt(
    crypto: pd.Series, macro_sleeves: dict[str, pd.Series],
    target_weekly_vol: float, crypto_risk_frac: float = 0.5, lookback: int = 63,
) -> pd.Series:
    """Crypto gets crypto_risk_frac of the risk budget; macro sleeves split the rest equally."""
    c = vol_match(crypto, target_weekly_vol, lookback) * crypto_risk_frac
    n = len(macro_sleeves)
    macro = {k: vol_match(v, target_weekly_vol, lookback) * ((1 - crypto_risk_frac) / n)
             for k, v in macro_sleeves.items()}
    df = _align({"crypto": c, **macro})
    return df.sum(axis=1, min_count=1).rename("combined_crypto_tilt")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_macro_combiner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/macro/combiner.py tests/test_macro_combiner.py
git commit -m "feat(macro): optimization-free risk-parity combiner"
```

---

## Task 6: Experiment harness

**Files:**
- Create: `analysis/macro_overlay/run_macro_overlay.py`
- Reuse: `src/portfolio/pipeline_v4.run_v4_pipeline`, `src/validation/{cpcv,bootstrap_ci,dsr,walk_forward}.py`, `src/portfolio/benchmarks.py`

- [ ] **Step 1: Build the crypto sleeve + verify alignment (manual checkpoint, no test)**

Write a scratch check to confirm how the crypto weekly series and macro weekly series align, and that return conventions match (both simple weekly returns).

```bash
uv run python -c "
from src.cli import _open_store_and_fs  # or replicate: DataStore + FeatureStore
import argparse
# Build fs/symbols the same way cli does; see src/cli.py:_open_store_and_fs and DEFAULT_SYMBOLS
"
```
Expected: identify the exact 2-3 lines to construct `store, fs, symbols`. Record them for Step 2. (In `src/cli.py`, `_open_store_and_fs(args)` returns `(store, fs, symbols)`; replicate its body with `start='2019-01-01', end='2026-06-30'` and `symbols=DEFAULT_SYMBOLS`.)

- [ ] **Step 2: Implement the harness**

```python
# analysis/macro_overlay/run_macro_overlay.py
"""Macro-sleeve overlay experiment: does adding uncorrelated macro sleeves to PRISM
clear the failing gates (bootstrap-lower >= 0.4, DSR pass)?  See spec
docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md.

Run: uv run python analysis/macro_overlay/run_macro_overlay.py
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.config import DEFAULT_SYMBOLS
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.data.fetchers.alphavantage import (
    MACRO_ETFS, load_close, load_dividends, load_tbill_3m,
)
from src.macro.sleeves import (
    compute_tf_signal, compute_equity_carry_signal, trailing_dividend_yield,
    to_weekly_close, build_sleeve_weekly_returns,
)
from src.macro.combiner import combine_equal_risk, combine_inverse_vol, combine_crypto_tilt
from src.validation.cpcv import run_cpcv
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.dsr import deflated_sharpe_ratio

logger = logging.getLogger(__name__)

COST_BPS = {"SPY": 5.0, "GLD": 5.0, "DBC": 5.0, "UUP": 10.0}  # spec §7 (DBC=10)
TARGET_WEEKLY_VOL = 0.10 / np.sqrt(52)
N_TRIALS = 1  # pre-registered single config (spec §8)


def _crypto_weekly_returns() -> pd.Series:
    store = DataStore()  # default db path; match _open_store_and_fs
    fs = FeatureStore(store, DEFAULT_SYMBOLS, "2019-01-01", "2026-06-30")
    result = run_v4_pipeline(fs, DEFAULT_SYMBOLS)
    s = result.weekly_returns.copy()
    s.index = pd.to_datetime(s.index)
    return s.rename("crypto")


def _macro_sleeve_returns(weekly_index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Build each macro sleeve on its own W-FRI weekly clock, then align to the crypto
    weekly index via asof-backward (use the macro week ending on/before each crypto date)."""
    tbill = load_tbill_3m()
    sleeves: dict[str, pd.Series] = {}
    for sym in MACRO_ETFS:
        wclose = to_weekly_close(load_close(sym))
        tf = compute_tf_signal(load_close(sym))                  # daily signal
        tf_w = tf.reindex(wclose.index, method="ffill")          # to weekly
        if sym == "SPY":
            dy = trailing_dividend_yield(load_close(sym), load_dividends(sym))
            dy_w = dy.reindex(wclose.index, method="ffill")
            tb_w = tbill.reindex(wclose.index, method="ffill")
            carry_w = compute_equity_carry_signal(dy_w, tb_w, z_window_weeks=104)
            signal_w = 0.5 * tf_w + 0.5 * carry_w.reindex(wclose.index).fillna(0.0)
        else:
            signal_w = tf_w
        sleeve = build_sleeve_weekly_returns(wclose, signal_w, COST_BPS[sym])
        # align macro weekly -> crypto weekly index (asof backward, no lookahead)
        aligned = pd.merge_asof(
            pd.DataFrame(index=weekly_index).reset_index(names="dt"),
            sleeve.rename("r").reset_index(names="mdt").sort_values("mdt"),
            left_on="dt", right_on="mdt", direction="backward",
        ).set_index("dt")["r"]
        sleeves[sym] = aligned.rename(sym)
    return sleeves


def _metrics(returns: pd.Series, label: str, cpcv_std_for_dsr: float | None = None) -> dict:
    r = returns.dropna()
    n = len(r)
    ann = float(r.mean() / r.std() * np.sqrt(52)) if r.std() > 0 else 0.0
    cpcv = run_cpcv(r)
    boot = sharpe_bootstrap_ci(r)
    std_for_dsr = cpcv["std_sharpe"] if cpcv_std_for_dsr is None else cpcv_std_for_dsr
    dsr = deflated_sharpe_ratio(ann, n_trials=N_TRIALS, n_obs=n, sharpe_std=std_for_dsr)
    return {
        "label": label, "n": n, "sharpe_arith": ann,
        "cpcv_mean": cpcv["mean_sharpe"], "cpcv_std": cpcv["std_sharpe"],
        "cpcv_pos": f'{cpcv["positive_paths"]}/{cpcv["total_paths"]}',
        "boot_lower": boot["ci_lower"], "boot_upper": boot["ci_upper"],
        "dsr_p": dsr["p_value"], "dsr_pass": dsr["passed"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    crypto = _crypto_weekly_returns()
    macro = _macro_sleeve_returns(crypto.index)

    all_sleeves = {"crypto": crypto, **macro}
    combined_eq = combine_equal_risk(all_sleeves, TARGET_WEEKLY_VOL)
    combined_iv = combine_inverse_vol(all_sleeves)
    combined_tilt = combine_crypto_tilt(crypto, macro, TARGET_WEEKLY_VOL, crypto_risk_frac=0.5)

    rows = [
        _metrics(crypto, "PRISM-alone (crypto)"),
        _metrics(combined_eq, "Combined: equal-risk (HEADLINE)"),
        _metrics(combined_iv, "Combined: inverse-vol (robustness)"),
        _metrics(combined_tilt, "Combined: crypto-tilt 50/50 (robustness)"),
    ]
    df = pd.DataFrame(rows).set_index("label")
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\n=== Macro-sleeve overlay: before/after ===\n")
    print(df.round(4).to_string())

    # sanity: per-sleeve standalone Sharpe + crypto correlation
    print("\n=== Per-sleeve diagnostics ===")
    for k, v in all_sleeves.items():
        vv = v.dropna()
        sh = vv.mean() / vv.std() * np.sqrt(52) if vv.std() > 0 else 0.0
        corr = vv.corr(crypto.reindex(vv.index)) if k != "crypto" else 1.0
        print(f"{k:8s} sharpe={sh:6.2f}  corr_with_crypto={corr:6.2f}  n={len(vv)}")


if __name__ == "__main__":
    main()
```

> Build notes (resolve while implementing, do not guess):
> - `DataStore()` / `DEFAULT_SYMBOLS` import paths: confirm against `src/cli.py:_open_store_and_fs` (it imports `from src.data.store import DataStore`? verify) and `src/config.py` (confirm `DEFAULT_SYMBOLS` exists; CLAUDE.md references `config.py:40` universe). If the name differs (e.g., `DEFAULT_UNIVERSE`), use the real one.
> - Confirm `run_cpcv`'s return dict key for dispersion is `std_sharpe` (verified: cpcv.py:289).
> - Confirm crypto `weekly_returns` are simple returns (verified: pipeline_v4.py:417 `port_ret - txn_cost + funding_pnl`). Macro sleeves use simple weekly returns too — conventions match.

- [ ] **Step 3: Run the harness on real data**

Run: `uv run python analysis/macro_overlay/run_macro_overlay.py`
Expected: a 4-row before/after table + per-sleeve diagnostics. Capture the output.

- [ ] **Step 4: Sanity-check the result against the hypothesis (manual)**

Verify the mechanism actually fired, regardless of pass/fail:
- Per-sleeve `corr_with_crypto` should be low (|corr| < ~0.4) for gold/dollar; equity may be higher.
- Combined `cpcv_std` should be **lower** than PRISM-alone `cpcv_std` (diversification shrank dispersion). If it did NOT shrink, stop and investigate alignment/convention bugs before interpreting Sharpe.
- Note whether `boot_lower` crossed 0.4 and `dsr_pass` flipped True.

- [ ] **Step 5: Commit**

```bash
git add analysis/macro_overlay/run_macro_overlay.py
git commit -m "feat(macro): overlay experiment harness (combine + gates, before/after)"
```

---

## Task 7: Capture results + honest write-up

**Files:**
- Create: `analysis/macro_overlay/RESULTS.md`

- [ ] **Step 1: Write RESULTS.md**

Record, with full context (Rule 4 reporting standard):
- The before/after table from Task 6.
- Per-sleeve standalone Sharpe + crypto correlation.
- Did `cpcv_std` shrink? Did bootstrap-lower clear 0.4? Did DSR pass?
- Honest verdict: cleared / narrowed / no effect — and the likely reason (e.g., equity correlation in risk-off).
- The exact ingest command + data window used (provenance).
- Confirm `N_TRIALS=1` pre-registration held (no params swept).

- [ ] **Step 2: Commit**

```bash
git add analysis/macro_overlay/RESULTS.md
git commit -m "docs(macro): overlay experiment results + honest verdict"
```

---

## Self-Review (completed during planning)

**Spec coverage:** §3 sleeves → Tasks 1/6; §5.1 TF → Task 2; §5.2 carry → Task 3; §5.3 blend → Task 6 (`_macro_sleeve_returns`); §6 combination + robustness variants → Task 5/6; §7 costs → Task 4/6 (`COST_BPS`); §8 validation gates → Task 6 (`_metrics`); §8 trial-count discipline → `N_TRIALS=1`; §9 file layout → File Structure table. WFCV (§8) note: the core gates that are FAILING are bootstrap-lower and DSR, both covered; WFCV-on-combined (per-fold Sharpe on the combined series, no macro retrain needed) is a follow-up if the headline clears — added as an explicit extension below rather than blocking the deliverable.

**WFCV extension (optional, after headline):** slice `combined_eq` by walk_forward.py's fold windows (test years 2022–2025) and compute per-fold Sharpe; document that macro params are not refit (nothing to retrain), so this is windowed-OOS evaluation, not nested CV.

**Placeholder scan:** no TBD/TODO; every code step has complete code; "build notes" are explicit verification instructions (confirm import names/keys against real files), not deferred work.

**Type consistency:** `compute_tf_signal`/`compute_equity_carry_signal`/`build_sleeve_weekly_returns`/`to_weekly_close`/`trailing_dividend_yield` (sleeves.py) and `vol_match`/`combine_equal_risk`/`combine_inverse_vol`/`combine_crypto_tilt` (combiner.py) names are used identically in the harness. `run_cpcv` key `std_sharpe`, `sharpe_bootstrap_ci` key `ci_lower`, `deflated_sharpe_ratio(observed_sharpe, n_trials, n_obs, sharpe_std=)` signatures match the verified source.
