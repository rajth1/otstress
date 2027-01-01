"""Export NEPSE bank prices from the nepseML Neon database to local CSV files.

Read-only: the session is opened in read-only mode and only SELECTs are run.
The connection URL is taken from DATABASE_URL, or asked for with hidden input.
It is never printed or saved.

Writes to data/private/ (ignored by Git):
    bank_prices.csv    one row per ticker and trading day
    bank_roster.csv    ticker, company name, status
    bank_flags.csv     large price drops to review (possible bonus/rights issues)
"""

import argparse
import csv
import getpass
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import psycopg2

PRICE_COLUMNS = [
    "symbol",
    "business_date",
    "high_price",
    "low_price",
    "close_price",
    "total_traded_quantity",
    "total_traded_value",
    "total_trades",
]
ROSTER_COLUMNS = ["symbol", "company_name", "status"]
FLAG_COLUMNS = [
    "symbol",
    "previous_date",
    "date",
    "previous_close",
    "close",
    "return",
    "median_bank_return",
    "reason",
]

# A drop is flagged if it is large outright, or large next to the other banks
# on the same day. Small bonus issues can still slip under both thresholds.
ABSOLUTE_DROP = -0.10
RELATIVE_DROP = -0.05


def fetch(conn):
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {', '.join(PRICE_COLUMNS)} FROM daily_prices ORDER BY symbol, business_date"
        )
        prices = cur.fetchall()
        cur.execute(f"SELECT {', '.join(ROSTER_COLUMNS)} FROM companies ORDER BY symbol")
        roster = cur.fetchall()
    return prices, roster


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def group_closes(prices):
    """Return {symbol: [(date, close), ...]} and the count of unusable closes."""
    closes = defaultdict(list)
    unusable = defaultdict(int)
    for row in prices:
        symbol, day, close = row[0], row[1], row[4]
        if close is None or close <= 0:
            unusable[symbol] += 1
        else:
            closes[symbol].append((day, float(close)))
    return closes, unusable


def find_flags(closes):
    moves = []
    by_interval = defaultdict(list)
    for symbol, series in closes.items():
        for (d0, c0), (d1, c1) in zip(series, series[1:]):
            r = c1 / c0 - 1
            moves.append((symbol, d0, d1, c0, c1, r))
            by_interval[(d0, d1)].append(r)

    flags = []
    for symbol, d0, d1, c0, c1, r in moves:
        # Compare only with banks whose return covers the same two dates.
        peers = by_interval[(d0, d1)]
        median = statistics.median(peers) if len(peers) >= 5 else None
        reasons = []
        if r <= ABSOLUTE_DROP:
            reasons.append("large drop")
        if median is not None and r - median <= RELATIVE_DROP:
            reasons.append("large drop versus other banks")
        if reasons:
            shown = "" if median is None else f"{median:.4f}"
            flags.append((symbol, d0, d1, c0, c1, f"{r:.4f}", shown, "; ".join(reasons)))
    return flags


def print_summary(prices, closes, unusable, flags):
    calendar = {row[1] for row in prices}
    print(
        f"\n{len(prices)} rows, {len({row[0] for row in prices})} tickers, "
        f"{len(calendar)} trading days, {min(calendar)} to {max(calendar)}\n"
    )
    print(f"{'ticker':<10}{'days':>6}{'missing':>9}{'bad close':>11}  first       last")
    for symbol in sorted({row[0] for row in prices}):
        days = [row[1] for row in prices if row[0] == symbol]
        print(
            f"{symbol:<10}{len(closes[symbol]):>6}{len(calendar) - len(days):>9}"
            f"{unusable[symbol]:>11}  {min(days)}  {max(days)}"
        )
    print(f"\n{len(flags)} price drops flagged for review")
    for f in flags:
        print(f"  {f[0]:<8} {f[2]}  {float(f[5]):+.1%}  {f[7]}")


def main():
    default_out = Path(__file__).resolve().parent.parent / "data" / "private"
    parser = argparse.ArgumentParser(description="Export NEPSE bank prices to CSV.")
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL")
    if not url:
        url = getpass.getpass("Paste your Neon connection URL (hidden), then Enter: ")
    url = url.strip().strip("'\"")
    if not url.startswith(("postgres://", "postgresql://")):
        sys.exit("That is not a postgresql:// URL. Nothing was exported.")

    try:
        conn = psycopg2.connect(url, connect_timeout=20)
    except psycopg2.OperationalError:
        # Driver messages can repeat parts of the URL, so they are not shown.
        sys.exit("Could not connect. Check the URL and your internet connection.")
    except psycopg2.Error:
        sys.exit("The connection URL is not valid. Copy it again from Neon.")

    try:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        prices, roster = fetch(conn)
    finally:
        conn.close()

    if not prices:
        sys.exit("The daily_prices table is empty. Nothing was exported.")

    closes, unusable = group_closes(prices)
    flags = find_flags(closes)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "bank_prices.csv", PRICE_COLUMNS, prices)
    write_csv(args.out / "bank_roster.csv", ROSTER_COLUMNS, roster)
    write_csv(args.out / "bank_flags.csv", FLAG_COLUMNS, flags)
    print_summary(prices, closes, unusable, flags)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
