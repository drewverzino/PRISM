"""URL builders, verified coverage tables, and listing helpers for the lake.

Earliest-month tables below were probed live on 2026-06-26 against the Binance
flat-file CDNs and S3 listing mirror. They are the authoritative backfill start
points; the latest available month is discovered at runtime via the S3 listing
(so the code does not hard-code an end date).
"""

from __future__ import annotations

import re
from datetime import date

from src.config import BINANCE_VISION_BASE, BINANCE_S3_LIST

# PRISM symbol -> Binance USDT pair (spot and USD-M perp share the ticker).
PAIR = lambda sym: f"{sym}USDT"  # noqa: E731

# --- Verified earliest 5m spot month (Binance global) ----------------------
SPOT_EARLIEST: dict[str, str] = {
    "BTC": "2017-08", "ETH": "2017-08", "LTC": "2017-12", "ADA": "2018-04",
    "XRP": "2018-05", "LINK": "2019-01", "DOGE": "2019-07", "BCH": "2019-11",
    "SOL": "2020-08", "DOT": "2020-08", "AVAX": "2020-09", "RUNE": "2020-09",
    "UNI": "2020-09", "NEAR": "2020-10", "AAVE": "2020-10", "FIL": "2020-10",
    "INJ": "2020-10", "ICP": "2021-05",
}

# --- Verified earliest funding / perp-klines month (USD-M) -----------------
PERP_EARLIEST: dict[str, str] = {
    "BTC": "2020-01", "ETH": "2020-01", "LINK": "2020-01", "XRP": "2020-01",
    "LTC": "2020-01", "ADA": "2020-01", "BCH": "2020-01", "DOGE": "2020-07",
    "DOT": "2020-08", "SOL": "2020-09", "AVAX": "2020-09", "UNI": "2020-09",
    "RUNE": "2020-09", "NEAR": "2020-10", "AAVE": "2020-10", "FIL": "2020-10",
    "ICP": "2021-05", "INJ": "2022-08",
}

# --- Verified earliest metrics (OI + L/S) date; metrics are DAILY files -----
# BTC 2020-09, INJ 2022-08, all other symbols 2021-12 (probe floor).
def metrics_earliest(sym: str) -> str:
    if sym == "BTC":
        return "2020-09-01"
    if sym == "INJ":
        return "2022-08-17"
    return "2021-12-01"


# ---------------------------------------------------------------------------
# Month / day enumeration
# ---------------------------------------------------------------------------

def months_between(earliest_ym: str, latest_ym: str) -> list[str]:
    """Inclusive list of 'YYYY-MM' from *earliest_ym* to *latest_ym*."""
    ey, em = (int(x) for x in earliest_ym.split("-"))
    ly, lm = (int(x) for x in latest_ym.split("-"))
    out: list[str] = []
    y, m = ey, em
    while (y, m) <= (ly, lm):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def days_in_month(ym: str, *, until: date | None = None) -> list[str]:
    """List of 'YYYY-MM-DD' days in *ym*, optionally capped at *until*."""
    y, m = (int(x) for x in ym.split("-"))
    nm_y, nm_m = (y + 1, 1) if m == 12 else (y, m + 1)
    from datetime import date as _d, timedelta
    d = _d(y, m, 1)
    end = _d(nm_y, nm_m, 1)
    out: list[str] = []
    while d < end:
        if until is not None and d > until:
            break
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def days_between(earliest_ymd: str, latest: date) -> list[str]:
    """Inclusive list of 'YYYY-MM-DD' from *earliest_ymd* to *latest* (date)."""
    from datetime import date as _d, timedelta
    y, m, dd = (int(x) for x in earliest_ymd.split("-"))
    d = _d(y, m, dd)
    out: list[str] = []
    while d <= latest:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# URL builders (Binance global)
# ---------------------------------------------------------------------------

def spot_klines_url(sym: str, ym: str, interval: str = "5m") -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/spot/monthly/klines/{p}/{interval}/{p}-{interval}-{ym}.zip"


def spot_klines_daily_url(sym: str, ymd: str, interval: str = "5m") -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/spot/daily/klines/{p}/{interval}/{p}-{interval}-{ymd}.zip"


def perp_klines_url(sym: str, ym: str, interval: str = "5m") -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/futures/um/monthly/klines/{p}/{interval}/{p}-{interval}-{ym}.zip"


def funding_url(sym: str, ym: str) -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/futures/um/monthly/fundingRate/{p}/{p}-fundingRate-{ym}.zip"


def metrics_url(sym: str, ymd: str) -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/futures/um/daily/metrics/{p}/{p}-metrics-{ymd}.zip"


def perp_klines_1d_url(sym: str, ym: str) -> str:
    """Monthly perp 1d klines (tiny — for the basis series)."""
    return perp_klines_url(sym, ym, interval="1d")


def bookdepth_url(sym: str, ymd: str) -> str:
    p = PAIR(sym)
    return f"{BINANCE_VISION_BASE}/futures/um/daily/bookDepth/{p}/{p}-bookDepth-{ymd}.zip"


# Binance futures bookDepth coverage begins ~2023. Conservative common floor.
BOOKDEPTH_FLOOR = "2023-06-01"


def s3_list_url(prefix: str, marker: str | None = None) -> str:
    url = f"{BINANCE_S3_LIST}?delimiter=/&prefix={prefix}"
    if marker:
        url += f"&marker={marker}"
    return url


# ---------------------------------------------------------------------------
# Latest-month discovery via S3 listing
# ---------------------------------------------------------------------------

_YM_RE = re.compile(r"-(\d{4}-\d{2})\.zip")


def latest_month_from_listing(xml: str) -> str | None:
    """Extract the latest 'YYYY-MM' from an S3 listing XML body."""
    months = sorted(set(_YM_RE.findall(xml)))
    return months[-1] if months else None


def spot_klines_prefix(sym: str, interval: str = "5m") -> str:
    return f"data/spot/monthly/klines/{PAIR(sym)}/{interval}/"


def funding_prefix(sym: str) -> str:
    return f"data/futures/um/monthly/fundingRate/{PAIR(sym)}/"
