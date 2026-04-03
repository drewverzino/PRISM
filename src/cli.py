"""PRISM command-line interface.

Entry point: ``python -m src <command> <subcommand> [options]``

Commands
--------
data backfill   — Historical data ingestion (all sources or a specific one)
data qc         — Data quality / coverage report (stub)
data export     — Export tables to Parquet (stub)
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

import pandas as pd

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.backfill import BackfillOrchestrator
from src.data.integrity import DataIntegrityChecker
from src.data.fetchers import FETCHER_REGISTRY
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("prism.cli")


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _handle_backfill(args: argparse.Namespace) -> int:
    """Run the backfill command and print a summary."""
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    end = args.end if args.end else date.today().isoformat()

    store = DataStore(DB_PATH)
    orchestrator = BackfillOrchestrator(store)

    try:
        if args.incremental:
            source = args.source if args.source else next(iter(FETCHER_REGISTRY))
            log.info("Incremental backfill — source: %s, symbols: %s", source, symbols)
            result = orchestrator.incremental_backfill(source, symbols)
            results = {source: result}
        elif args.source:
            start = args.start if args.start else "2022-01-01"
            log.info(
                "Backfill — source: %s, symbols: %s, %s → %s",
                args.source, symbols, start, end,
            )
            result = orchestrator.backfill_source(args.source, symbols, start, end)
            results = {args.source: result}
        else:
            start = args.start if args.start else "2022-01-01"
            log.info(
                "Backfill — ALL sources, symbols: %s, %s → %s", symbols, start, end
            )
            results = orchestrator.backfill_all(symbols, start, end)

        # Print summary
        print("\n--- Backfill Summary ---")
        any_error = False
        for source, res in results.items():
            status_icon = "OK" if res.status == "success" else "ERROR"
            print(f"  [{status_icon}] {source}: {res.total_rows} rows")
            for table, rows in res.tables_written.items():
                print(f"        {table}: {rows} rows")
            if res.error_msg:
                print(f"        Error: {res.error_msg}")
                any_error = True
        print()

        return 1 if any_error else 0

    finally:
        store.close()


def _handle_qc(args: argparse.Namespace) -> int:
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    store = DataStore(DB_PATH)
    try:
        checker = DataIntegrityChecker(store)
        report = checker.coverage_report(symbols)
        pd.set_option("display.max_rows", 200)
        pd.set_option("display.width", 120)
        pd.set_option("display.max_colwidth", 20)
        print("\n=== PRISM Data Coverage Report ===\n")
        print(report.to_string(index=False))
        empty = report[report["total_rows"] == 0]
        if not empty.empty:
            print(f"\nWARN  {len(empty)} table/symbol combinations have 0 rows:")
            for _, row in empty.iterrows():
                print(f"   {row['table']:20s}  {row['symbol']}")
        gaps = report[report["gap_count"] > 0]
        if not gaps.empty:
            print(f"\nWARN  {len(gaps)} table/symbol combinations have data gaps:")
            for _, row in gaps.iterrows():
                print(f"   {row['table']:20s}  {row['symbol']}  ({row['gap_count']} gaps)")
        else:
            print("\nOK  No data gaps detected.")
    finally:
        store.close()
    return 0


def _handle_export(args: argparse.Namespace) -> int:
    output = args.output if args.output else "exports"
    print(f"Export not yet implemented (output: {output})")
    return 0


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism",
        description="PRISM — Probabilistic Regime-Integrated Signal Management",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # --- data command ---
    data_parser = subparsers.add_parser("data", help="Data ingestion and quality commands")
    data_sub = data_parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    data_sub.required = True

    # data backfill
    backfill_parser = data_sub.add_parser(
        "backfill", help="Fetch historical data and store in SQLite"
    )
    backfill_parser.add_argument(
        "--start",
        metavar="DATE",
        default=None,
        help="ISO-8601 start date (default: 2022-01-01)",
    )
    backfill_parser.add_argument(
        "--end",
        metavar="DATE",
        default=None,
        help="ISO-8601 end date (default: today)",
    )
    backfill_parser.add_argument(
        "--source",
        metavar="SOURCE",
        default=None,
        help=f"Data source to backfill. One of: {', '.join(sorted(FETCHER_REGISTRY))}. "
             "Omit to run all sources.",
    )
    backfill_parser.add_argument(
        "--symbols",
        nargs="+",
        metavar="SYMBOL",
        default=None,
        help=f"Symbols to fetch (default: {' '.join(DEFAULT_SYMBOLS)})",
    )
    backfill_parser.add_argument(
        "--incremental",
        action="store_true",
        default=False,
        help="Resume from last stored date instead of --start",
    )
    backfill_parser.set_defaults(handler=_handle_backfill)

    # data qc
    qc_parser = data_sub.add_parser("qc", help="Data quality / coverage report")
    qc_parser.add_argument(
        "--symbols",
        nargs="+",
        metavar="SYMBOL",
        default=None,
        help="Symbols to check",
    )
    qc_parser.set_defaults(handler=_handle_qc)

    # data export
    export_parser = data_sub.add_parser("export", help="Export tables to Parquet")
    export_parser.add_argument(
        "--output",
        metavar="DIR",
        default="exports",
        help="Output directory (default: exports/)",
    )
    export_parser.set_defaults(handler=_handle_export)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "handler"):
        parser.print_help()
        sys.exit(1)

    exit_code = args.handler(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
