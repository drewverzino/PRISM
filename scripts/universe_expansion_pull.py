"""Universe expansion -- probe-first data pull for altcoin candidates.

Workflow
--------
1. Probe Gate.io /futures/usdt/contracts to confirm which candidates have
   active USDT perp contracts.
2. Patch GATE_SYMBOL_MAP and YF_SYMBOL_MAP in-memory for the confirmed set.
3. Run BackfillOrchestrator for:
   - yfinance   -> ohlcv_spot           (all 16 candidates)
   - gate        -> funding_rate, open_interest, liquidations, long_short_ratio
                   (confirmed Gate contracts only)
4. Query prism.db and print a coverage matrix.

Usage
-----
    uv run python scripts/universe_expansion_pull.py
    uv run python scripts/universe_expansion_pull.py --start 2021-01-01 --end 2026-01-01
    uv run python scripts/universe_expansion_pull.py --dry-run   # probe only, no DB writes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

# ---------------------------------------------------------------------------
# Path resolution -- works from both the main repo and a git worktree
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent  # scripts/../ = worktree or main repo root
_DB_CANDIDATE = _REPO_ROOT / "data" / "prism.db"

if not _DB_CANDIDATE.exists():
    # Running from a worktree -- main data dir is 3 levels up (.claude/worktrees/<name>)
    _MAIN_REPO = _REPO_ROOT.parent.parent.parent
    _DB_CANDIDATE = _MAIN_REPO / "data" / "prism.db"

DB_PATH = _DB_CANDIDATE
sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Candidate map: PRISM symbol -> (yfinance ticker, Gate.io contract name)
# MATIC and POL both included -- probe determines which is active.
# ARB uses CoinMarketCap-disambiguated ticker (same as existing config.py).
# ---------------------------------------------------------------------------

CANDIDATES: dict[str, tuple[str, str]] = {
    "DOGE":  ("DOGE-USD",     "DOGE_USDT"),
    "XRP":   ("XRP-USD",      "XRP_USDT"),
    "ADA":   ("ADA-USD",      "ADA_USDT"),
    "DOT":   ("DOT-USD",      "DOT_USDT"),
    "MATIC": ("MATIC-USD",    "MATIC_USDT"),
    "POL":   ("POL-USD",      "POL_USDT"),
    "NEAR":  ("NEAR-USD",     "NEAR_USDT"),
    "UNI":   ("UNI-USD",      "UNI_USDT"),
    "ATOM":  ("ATOM-USD",     "ATOM_USDT"),
    "FIL":   ("FIL-USD",      "FIL_USDT"),
    "ARB":   ("ARB11841-USD", "ARB_USDT"),
    "OP":    ("OP-USD",       "OP_USDT"),
    "APT":   ("APT-USD",      "APT_USDT"),
    "SUI":   ("SUI-USD",      "SUI_USDT"),
    "TRX":   ("TRX-USD",      "TRX_USDT"),
    "LTC":   ("LTC-USD",      "LTC_USDT"),
}

_GATE_CONTRACTS_URL = "https://api.gateio.ws/api/v4/futures/usdt/contracts"
_PERP_TABLES = ["funding_rate", "open_interest", "liquidations", "long_short_ratio"]
_ALL_TABLES   = ["ohlcv_spot"] + _PERP_TABLES


# ---------------------------------------------------------------------------
# Step 1: Probe Gate.io contracts
# ---------------------------------------------------------------------------

def probe_gate_contracts() -> frozenset[str]:
    """Return the set of all active Gate.io USDT perp contract names."""
    print("Probing Gate.io -- listing all active USDT perp contracts...")
    resp = httpx.get(_GATE_CONTRACTS_URL, timeout=30)
    resp.raise_for_status()
    names = frozenset(item["name"] for item in resp.json())
    print(f"  Found {len(names)} active contracts on Gate.io.")
    return names


def build_confirmed_maps(
    active_contracts: frozenset[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (confirmed_gate_map, yf_map) for all candidates.

    confirmed_gate_map: symbol -> gate contract (only when contract is active)
    yf_map:             symbol -> yfinance ticker (all candidates)
    """
    confirmed_gate: dict[str, str] = {}
    yf_map: dict[str, str] = {}

    print("\nCandidate resolution:")
    print(f"  {'Symbol':<8}  {'Gate contract':<16}  {'Gate status':<20}  YF ticker")
    print(f"  {'-'*8}  {'-'*16}  {'-'*20}  {'-'*20}")

    for sym, (yf_ticker, gate_contract) in CANDIDATES.items():
        yf_map[sym] = yf_ticker
        if gate_contract in active_contracts:
            confirmed_gate[sym] = gate_contract
            status = "CONFIRMED"
        else:
            status = "NOT FOUND"
        print(f"  {sym:<8}  {gate_contract:<16}  {status:<20}  {yf_ticker}")

    print(f"\n  {len(confirmed_gate)} / {len(CANDIDATES)} candidates have active Gate perp contracts.")
    return confirmed_gate, yf_map


# ---------------------------------------------------------------------------
# Step 2: Patch config dicts and run BackfillOrchestrator
# ---------------------------------------------------------------------------

def run_backfills(
    confirmed_gate: dict[str, str],
    yf_map: dict[str, str],
    start: str,
    end: str,
    dry_run: bool,
) -> None:
    """Patch config maps in-memory, then run backfills."""
    import src.config as cfg

    # Patch in-place so all already-imported fetchers see the new entries
    cfg.YF_SYMBOL_MAP.update(yf_map)
    cfg.GATE_SYMBOL_MAP.update(confirmed_gate)

    if dry_run:
        print("\n[DRY RUN] Config maps patched. Skipping backfill and DB writes.")
        return

    from src.data.store import DataStore
    from src.data.backfill import BackfillOrchestrator

    if not DB_PATH.exists():
        print(f"\nERROR: prism.db not found at {DB_PATH}. Run backfill from the main repo first.")
        sys.exit(1)

    store = DataStore(DB_PATH)
    orch  = BackfillOrchestrator(store)

    all_symbols = list(CANDIDATES.keys())

    # ---- yfinance: OHLCV for all candidates ----
    print(f"\n[1/2] yfinance OHLCV -- {len(all_symbols)} candidates  ({start} -> {end})")
    t0 = time.monotonic()
    r_yf = orch.backfill_source("yfinance", all_symbols, start, end)
    elapsed = time.monotonic() - t0
    if r_yf.status == "error":
        print(f"  ERROR: {r_yf.error_msg}")
    else:
        per_table = ", ".join(f"{t}:{n}" for t, n in r_yf.tables_written.items())
        print(f"  {r_yf.total_rows} rows upserted  ({elapsed:.1f}s)  [{per_table}]")

    # ---- Gate.io: perp data for confirmed candidates ----
    if confirmed_gate:
        confirmed_syms = list(confirmed_gate.keys())
        print(f"\n[2/2] Gate.io perp  -- {len(confirmed_syms)} confirmed contracts  ({start} -> {end})")
        t0 = time.monotonic()
        r_gate = orch.backfill_source("gate", confirmed_syms, start, end)
        elapsed = time.monotonic() - t0
        if r_gate.status == "error":
            print(f"  ERROR: {r_gate.error_msg}")
        else:
            per_table = ", ".join(f"{t}:{n}" for t, n in r_gate.tables_written.items())
            print(f"  {r_gate.total_rows} rows upserted  ({elapsed:.1f}s)  [{per_table}]")
    else:
        print("\n[2/2] Gate.io: no confirmed contracts to pull.")

    store.close()


# ---------------------------------------------------------------------------
# Step 3: Coverage matrix
# ---------------------------------------------------------------------------

def build_coverage_matrix(symbols: list[str]) -> pd.DataFrame:
    """Query prism.db and return a per-symbol coverage DataFrame."""
    import sqlite3

    conn = sqlite3.connect(str(DB_PATH))
    rows = []

    for sym in sorted(symbols):
        row: dict = {"symbol": sym}
        for table in _ALL_TABLES:
            try:
                r = conn.execute(
                    f"SELECT MIN(date), MAX(date), COUNT(*) FROM {table} WHERE symbol=?",
                    (sym,),
                ).fetchone()
            except Exception:
                r = None

            if r and r[2] and r[2] > 0:
                row[table] = f"{r[0]}->{r[1]} ({r[2]}d)"
            else:
                row[table] = "--"
        rows.append(row)

    conn.close()
    return pd.DataFrame(rows).set_index("symbol")


def print_coverage_matrix(df: pd.DataFrame) -> None:
    """Print the coverage matrix and a Go/No-Go summary."""
    WIDTH = 130
    print("\n" + "=" * WIDTH)
    print("UNIVERSE EXPANSION -- COVERAGE MATRIX")
    print("=" * WIDTH)

    # Column headers abbreviated for readability
    rename = {
        "ohlcv_spot":        "ohlcv_spot",
        "funding_rate":      "funding_rate",
        "open_interest":     "open_interest",
        "liquidations":      "liquidations",
        "long_short_ratio":  "l/s_ratio",
    }
    display = df.rename(columns=rename)
    pd.set_option("display.max_colwidth", 30)
    pd.set_option("display.width", WIDTH)
    print(display.to_string())
    print("=" * WIDTH)

    # ---- Go/No-Go summary ----
    print("\nGO / NO-GO SUMMARY")
    print("  Criterion: ohlcv_spot start <= 2022-07-01 (covers 2022 bear market)")
    print("  Criterion: funding_rate start <= 2022-07-01 (TFS/CTS eligible)")
    print()

    tfl_ok: list[str]    = []
    perps_ok: list[str]  = []
    limited: list[str]   = []
    no_data: list[str]   = []

    for sym in df.index:
        spot_cell = df.loc[sym, "ohlcv_spot"]
        fund_cell = df.loc[sym, "funding_rate"]

        has_spot  = spot_cell != "--"
        has_perps = fund_cell != "--"

        spot_start  = spot_cell.split("->")[0] if has_spot else None
        perps_start = fund_cell.split("->")[0] if has_perps else None

        spot_deep  = has_spot  and spot_start  <= "2022-07-01"
        perps_deep = has_perps and perps_start <= "2022-07-01"

        if not has_spot:
            no_data.append(sym)
        elif spot_deep and perps_deep:
            perps_ok.append(sym)
        elif spot_deep:
            if has_perps:
                limited.append(f"{sym} (perps from {perps_start})")
            else:
                tfl_ok.append(sym)
        else:
            # Has some spot data but too short
            limited.append(f"{sym} (spot from {spot_start})")

    print(f"  FULL (TFL + TFS/CTS eligible -- spot+perps from <= 2022-07):")
    for s in sorted(perps_ok):
        print(f"    {s}")

    print(f"\n  TFL ONLY (spot deep, no perp data):")
    for s in sorted(tfl_ok):
        print(f"    {s}")

    print(f"\n  LIMITED (shorter history):")
    for s in sorted(limited):
        print(f"    {s}")

    print(f"\n  NO OHLCV DATA:")
    for s in sorted(no_data):
        print(f"    {s}")

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe Gate.io + pull altcoin data for universe expansion.")
    p.add_argument("--start",   default="2022-01-01", help="Backfill start date (ISO-8601)")
    p.add_argument("--end",     default="2026-01-01", help="Backfill end date (ISO-8601)")
    p.add_argument("--dry-run", action="store_true",  help="Probe only -- no DB writes")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"DB path : {DB_PATH}")
    print(f"Range   : {args.start} -> {args.end}")
    print(f"Mode    : {'DRY RUN (probe only)' if args.dry_run else 'LIVE (probe + pull + store)'}")
    print()

    # Step 1: Probe Gate.io
    active_contracts = probe_gate_contracts()
    confirmed_gate, yf_map = build_confirmed_maps(active_contracts)

    # Step 2: Backfill
    run_backfills(confirmed_gate, yf_map, args.start, args.end, args.dry_run)

    # Step 3: Coverage matrix
    if not args.dry_run:
        print("\nQuerying prism.db for coverage matrix...")
        matrix = build_coverage_matrix(list(CANDIDATES.keys()))
        print_coverage_matrix(matrix)

        # Print suggested config.py additions
        _print_config_suggestions(confirmed_gate, yf_map)


def _print_config_suggestions(confirmed_gate: dict, yf_map: dict) -> None:
    """Print ready-to-paste config.py additions."""
    print("\nSUGGESTED config.py ADDITIONS")
    print("  Add to YF_SYMBOL_MAP:")
    for sym, yf_ticker in sorted(yf_map.items()):
        print(f'    "{sym}": "{yf_ticker}",')

    print("\n  Add to GATE_SYMBOL_MAP (confirmed active contracts only):")
    for sym, contract in sorted(confirmed_gate.items()):
        print(f'    "{sym}": "{contract}",')


if __name__ == "__main__":
    main()
