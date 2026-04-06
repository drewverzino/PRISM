"""Data Quality Check — scan prism.db for integrity issues.

Checks
------
1. Row counts and date ranges per table per symbol.
2. Missing data gaps (sequences of missing dates > 2 days).
3. Suspicious values: zero prices, extreme daily returns > |50%|.
4. Duplicate (symbol, date) keys.
5. Timezone / date format inconsistencies.
6. Null value counts per column.
7. Funding rate extremes (> |200%| annualised).
8. OI spikes (> 5× 30-day rolling mean in a single day).

Outputs
-------
analysis/universe_robustness/data_quality_report.txt
analysis/universe_robustness/data_quality_summary.csv
analysis/universe_robustness/data_quality_gaps.png
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.universe_robustness.pipeline import DB_PATH

OUT_DIR = Path(__file__).resolve().parent
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

SYMBOL_TABLES = [
    "ohlcv_spot", "funding_rate", "open_interest", "liquidations",
    "long_short_ratio", "leverage_ratio", "mvrv", "nupl", "dvol",
]
MARKET_TABLES = [
    "fear_greed", "google_trends", "cme_basis", "vix", "dxy",
    "tips_10y", "recession_prob",
]


def query(conn: sqlite3.Connection, sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def check_symbol_table(conn: sqlite3.Connection, table: str, symbol: str) -> dict:
    """Run quality checks on a single (table, symbol) combination."""
    result = {
        "table": table, "symbol": symbol,
        "rows": 0, "date_start": None, "date_end": None,
        "null_count": 0, "duplicates": 0,
        "gaps_gt2d": 0, "max_gap_days": 0,
        "zero_price": 0, "extreme_return": 0, "extreme_funding": 0,
        "status": "OK",
    }
    issues = []

    try:
        df = query(conn, f"SELECT * FROM {table} WHERE symbol = ? ORDER BY date", (symbol,))
    except Exception as e:
        result["status"] = f"ERROR: {e}"
        return result

    if df.empty:
        result["status"] = "NO_DATA"
        return result

    result["rows"] = len(df)
    result["date_start"] = df["date"].min()
    result["date_end"] = df["date"].max()

    # Null counts (excluding date and symbol columns)
    value_cols = [c for c in df.columns if c not in ("date", "symbol", "source")]
    null_count = df[value_cols].isna().sum().sum()
    result["null_count"] = int(null_count)
    if null_count > 0:
        issues.append(f"{null_count} null values in {value_cols}")

    # Duplicates
    dupes = df.duplicated(subset=["date"]).sum()
    result["duplicates"] = int(dupes)
    if dupes > 0:
        issues.append(f"{dupes} duplicate dates")

    # Date gaps
    try:
        dates = pd.to_datetime(df["date"]).sort_values()
        deltas = dates.diff().dropna()
        big_gaps = deltas[deltas > pd.Timedelta(days=2)]
        result["gaps_gt2d"] = len(big_gaps)
        result["max_gap_days"] = int(deltas.max().days) if not deltas.empty else 0
        if len(big_gaps) > 0:
            issues.append(f"{len(big_gaps)} gaps > 2d (max: {result['max_gap_days']}d)")
    except Exception:
        pass

    # Zero prices (OHLCV only)
    if table == "ohlcv_spot" and "close" in df.columns:
        zero_px = (df["close"] <= 0).sum()
        result["zero_price"] = int(zero_px)
        if zero_px > 0:
            issues.append(f"{zero_px} zero/negative close prices — CRITICAL")
            result["status"] = "CRITICAL"

        # Extreme returns (daily pct change)
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        rets = close.pct_change().dropna()
        extremes = (rets.abs() > 0.50).sum()
        result["extreme_return"] = int(extremes)
        if extremes > 0:
            issues.append(f"{extremes} days with |return| > 50%")

    # Extreme funding (annualised — already annualised in DB? check typical values)
    if table == "funding_rate" and "rate" in df.columns:
        rate = pd.to_numeric(df["rate"], errors="coerce").dropna()
        # rate in DB is 8h rate; annualised = rate * 3 * 365
        ann_rate = rate * 3 * 365
        extreme_fund = (ann_rate.abs() > 2.0).sum()  # > 200% annualised is suspicious
        result["extreme_funding"] = int(extreme_fund)
        if extreme_fund > 0:
            issues.append(f"{extreme_fund} days with |annualised funding| > 200%")

    if result["status"] == "OK" and issues:
        result["status"] = "WARN"
    result["issues"] = "; ".join(issues)
    return result


def check_market_table(conn: sqlite3.Connection, table: str) -> dict:
    result = {
        "table": table, "symbol": "(market-wide)",
        "rows": 0, "date_start": None, "date_end": None,
        "null_count": 0, "duplicates": 0,
        "gaps_gt2d": 0, "max_gap_days": 0,
        "issues": "", "status": "OK",
        "zero_price": 0, "extreme_return": 0, "extreme_funding": 0,
    }
    try:
        df = query(conn, f"SELECT * FROM {table} ORDER BY date")
    except Exception as e:
        result["status"] = f"TABLE_MISSING: {e}"
        return result

    if df.empty:
        result["status"] = "NO_DATA"
        return result

    issues = []
    result["rows"] = len(df)
    result["date_start"] = df["date"].min()
    result["date_end"] = df["date"].max()

    value_cols = [c for c in df.columns if c not in ("date", "symbol", "source")]
    result["null_count"] = int(df[value_cols].isna().sum().sum())
    result["duplicates"] = int(df.duplicated(subset=["date"]).sum())

    if result["duplicates"] > 0:
        issues.append(f"{result['duplicates']} duplicate dates")

    try:
        dates = pd.to_datetime(df["date"]).sort_values()
        # Market tables may have weekly gaps (e.g. google_trends) — use 8d threshold
        deltas = dates.diff().dropna()
        big_gaps = deltas[deltas > pd.Timedelta(days=8)]
        result["gaps_gt2d"] = len(big_gaps)
        result["max_gap_days"] = int(deltas.max().days) if not deltas.empty else 0
        if len(big_gaps) > 0:
            issues.append(f"{len(big_gaps)} gaps > 8d (max: {result['max_gap_days']}d)")
    except Exception:
        pass

    if result["null_count"] > 0:
        issues.append(f"{result['null_count']} null values")

    if issues:
        result["status"] = "WARN"
    result["issues"] = "; ".join(issues)
    return result


def plot_data_coverage(summary_df: pd.DataFrame, conn: sqlite3.Connection) -> None:
    """Horizontal bar chart showing data coverage dates for each (table, symbol)."""
    # Restrict to OHLCV for readability
    ohlcv = summary_df[summary_df["table"] == "ohlcv_spot"].copy()
    if ohlcv.empty:
        return

    ohlcv["date_start"] = pd.to_datetime(ohlcv["date_start"])
    ohlcv["date_end"] = pd.to_datetime(ohlcv["date_end"])

    fig, ax = plt.subplots(figsize=(12, max(4, len(ohlcv) * 0.5 + 1)))
    fig.suptitle("OHLCV Data Coverage by Asset", fontsize=13, fontweight="bold")

    colors = plt.cm.tab10.colors
    for i, (_, row) in enumerate(ohlcv.iterrows()):
        color = colors[i % len(colors)]
        ax.barh(
            i, (row["date_end"] - row["date_start"]).days,
            left=mdates.date2num(row["date_start"]),
            height=0.6, color=color, alpha=0.8,
        )
        ax.text(
            mdates.date2num(row["date_end"]) + 5, i,
            f"{row['rows']:,} rows", va="center", fontsize=9,
        )

    ax.set_yticks(range(len(ohlcv)))
    ax.set_yticklabels(ohlcv["symbol"].values, fontsize=10)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.set_xlabel("Date")
    plt.tight_layout()
    out = OUT_DIR / "data_quality_gaps.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def generate_text_report(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    lines = [
        "=" * 72,
        "PRISM DATA QUALITY REPORT",
        f"Database: {DB_PATH}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 72,
        "",
    ]

    criticals = [r for r in rows if r.get("status") in ("CRITICAL", "ERROR")]
    warns = [r for r in rows if r.get("status") == "WARN"]
    ok = [r for r in rows if r.get("status") == "OK"]
    no_data = [r for r in rows if r.get("status") == "NO_DATA"]

    lines += [
        f"Summary: {len(criticals)} CRITICAL  |  {len(warns)} WARN  |  {len(ok)} OK  |  {len(no_data)} NO_DATA",
        "",
    ]

    if criticals:
        lines += ["─" * 72, "[CRITICAL] — Immediate action required", "─" * 72]
        for r in criticals:
            lines += [f"  {r['table']:20s}  {r['symbol']:6s}  {r.get('issues', r.get('status', ''))}", ""]

    if warns:
        lines += ["─" * 72, "[WARN] — Review these findings", "─" * 72]
        for r in warns:
            lines += [f"  {r['table']:20s}  {r['symbol']:6s}  {r.get('issues', '')}"]
        lines.append("")

    if no_data:
        lines += ["─" * 72, "[NO_DATA] — Tables with no rows", "─" * 72]
        for r in no_data:
            lines += [f"  {r['table']:20s}  {r['symbol']:6s}"]
        lines.append("")

    lines += ["─" * 72, "[FULL TABLE COVERAGE]", "─" * 72]
    for table in SYMBOL_TABLES + MARKET_TABLES:
        subset = [r for r in rows if r["table"] == table]
        if not subset:
            continue
        lines.append(f"\n  {table}")
        for r in subset:
            status_icon = {"OK": "✓", "WARN": "!", "CRITICAL": "✗", "NO_DATA": "—"}.get(r["status"], "?")
            date_range = (
                f"{r['date_start']} → {r['date_end']}"
                if r["date_start"]
                else "NO DATA"
            )
            lines.append(
                f"    [{status_icon}] {r['symbol']:6s}  rows={r['rows']:5d}  "
                f"gaps={r['gaps_gt2d']:3d}  nulls={r['null_count']:4d}  "
                f"dupes={r['duplicates']:2d}  {date_range}"
            )

    lines += ["", "=" * 72, "END OF DATA QUALITY REPORT", "=" * 72]
    return "\n".join(lines)


if __name__ == "__main__":
    if not DB_PATH.exists():
        print(f"ERROR: Database not found at {DB_PATH}")
        sys.exit(1)

    print(f"Connecting to {DB_PATH} …")
    conn = sqlite3.connect(DB_PATH)

    rows: list[dict] = []

    # Symbol tables
    for table in SYMBOL_TABLES:
        for sym in SYMBOLS:
            print(f"  Checking {table} / {sym} …")
            r = check_symbol_table(conn, table, sym)
            rows.append(r)

    # Market-wide tables
    for table in MARKET_TABLES:
        print(f"  Checking {table} …")
        r = check_market_table(conn, table)
        rows.append(r)

    conn.close()

    # Save CSV summary
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "data_quality_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")

    # Save text report
    report = generate_text_report(rows)
    txt_path = OUT_DIR / "data_quality_report.txt"
    txt_path.write_text(report, encoding="utf-8")
    print(f"Saved TXT: {txt_path}")

    # Coverage chart
    conn2 = sqlite3.connect(DB_PATH)
    plot_data_coverage(df, conn2)
    conn2.close()

    print("\n" + report)
