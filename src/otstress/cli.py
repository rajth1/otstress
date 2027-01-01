"""Stress-test a portfolio with optimal transport."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, data


def _add_prepare(commands) -> None:
    p = commands.add_parser("prepare", help="clean returns from a price file")
    p.add_argument("file", help="CSV of prices or returns")
    p.add_argument("--layout", choices=data.LAYOUTS, default="long")
    p.add_argument("--out", default="returns.csv", help="where to write the returns")
    p.add_argument("--quality", help="where to write the JSON quality report")
    p.add_argument("--date-col", default="date")
    p.add_argument("--symbol-col", default="symbol")
    p.add_argument("--value-col", default="close", help="price column (long and series)")
    p.add_argument("--date-format", help="for example %%m/%%d/%%Y. The default is ISO dates")
    p.add_argument("--thousands", help="thousands separator used in the numbers")
    p.add_argument("--symbols", help="comma-separated tickers to keep")
    p.add_argument("--name", help="name for a single series")
    p.add_argument("--json", action="store_true", help="print the quality report as JSON")
    p.set_defaults(run=_run_prepare)


def _run_prepare(args) -> int:
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    prepared = data.prepare(
        args.file,
        args.layout,
        date_col=args.date_col,
        symbol_col=args.symbol_col,
        value_col=args.value_col,
        date_format=args.date_format,
        thousands=args.thousands,
        symbols=symbols,
        name=args.name,
    )
    quality_path = args.quality or str(Path(args.out).with_suffix(".quality.json"))
    data.write_returns(prepared.returns, args.out)
    data.write_json(prepared.quality, quality_path)
    if args.json:
        print(json.dumps(prepared.quality, indent=2, allow_nan=False))
    else:
        print(data.quality_summary(prepared.quality))
        print(f"\nWrote {args.out} and {quality_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="otstress", description=__doc__)
    parser.add_argument("--version", action="version", version=f"otstress {__version__}")
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")
    _add_prepare(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError) as error:
        print(f"otstress: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
