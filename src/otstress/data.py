"""Read price, return and weight files, clean them, and report what was found.

Nothing is filled, adjusted or guessed. Dates that cannot be used are removed
and listed in the data-quality report.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import InputError

LAYOUTS = ("long", "wide", "returns", "series")

# A return over more calendar days than this is reported.
LONG_GAP_DAYS = 4

# Possible corporate actions: a large drop outright, or a large drop next to
# the median of at least MIN_PEERS tickers over the same dates.
ABSOLUTE_DROP = -0.10
RELATIVE_DROP = -0.05
MIN_PEERS = 5

CORPORATE_ACTION_NOTE = (
    "Nothing was adjusted. Small bonus or rights issues can fall under both "
    "thresholds and be missed."
)

_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
# Groups of two are allowed because South Asian files write 12,34,567.
_GROUPED = re.compile(r"[+-]?\d{1,3}(,\d{2,3})*,\d{3}(\.\d+)?")


@dataclass
class Prepared:
    """Clean simple returns, one row per end date, and the quality report."""

    returns: pd.DataFrame
    quality: dict


# ---------------------------------------------------------------- reading


def _read_table(path: str | Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Return the header and the rows, each with its line number."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = [name.strip() for name in next(reader, [])]
            if not header:
                raise InputError(f"{path}: the file is empty")
            repeated = sorted({name for name in header if header.count(name) > 1})
            if repeated:
                raise InputError(f"{path}: repeated column names: {', '.join(repeated)}")
            rows = []
            for row in reader:
                if not any(cell.strip() for cell in row):
                    continue
                if len(row) != len(header):
                    raise InputError(
                        f"{path}, line {reader.line_num}: expected {len(header)} columns, "
                        f"found {len(row)}"
                    )
                rows.append((reader.line_num, [cell.strip() for cell in row]))
    except UnicodeDecodeError:
        raise InputError(f"{path}: the file is not UTF-8 text") from None
    except csv.Error as error:
        raise InputError(f"{path}: not a readable CSV file ({error})") from None
    if not rows:
        raise InputError(f"{path}: the file has a header but no rows")
    return header, rows


def _column(header: list[str], name: str, path) -> int:
    if name not in header:
        raise InputError(f"{path}: no column named '{name}'. Columns are: {', '.join(header)}")
    return header.index(name)


def _parse_number(text: str, where: str, what: str, thousands: str | None) -> float:
    if thousands and _GROUPED.fullmatch(text.replace(thousands, ",")):
        text = text.replace(thousands, "")
    if not _NUMBER.fullmatch(text):
        hint = ""
        if thousands is None and _GROUPED.fullmatch(text):
            hint = ". If commas separate thousands, set the thousands option to ','"
        raise InputError(f"{where}: {what} '{text}' is not a number{hint}")
    value = float(text)
    if not math.isfinite(value):
        raise InputError(f"{where}: {what} '{text}' is too large")
    return value


def _parse_date(text: str, where: str, date_format: str | None) -> pd.Timestamp:
    try:
        return pd.Timestamp(datetime.strptime(text, date_format or "%Y-%m-%d"))
    except ValueError:
        if date_format:
            message = f"date '{text}' does not match the format '{date_format}'"
        else:
            message = (
                f"date '{text}' is not in ISO form (YYYY-MM-DD). Set the date format, "
                "for example %m/%d/%Y or %d/%m/%Y"
            )
        raise InputError(f"{where}: {message}") from None


def _read_cells(
    path, layout, date_col, symbol_col, value_col, date_format, thousands, symbols, name
) -> tuple[dict, list[pd.Timestamp], list[str], int, int]:
    """Read every value as {(date, symbol): number}."""
    header, rows = _read_table(path)
    date_at = _column(header, date_col, path)
    what = "return" if layout == "returns" else "price"

    if layout == "long":
        symbol_at, value_at = _column(header, symbol_col, path), _column(header, value_col, path)
    elif layout == "series":
        value_at = _column(header, value_col, path)
        columns = [(value_at, name or value_col)]
    else:
        columns = [(i, c) for i, c in enumerate(header) if i != date_at]
        if symbols:
            columns = [(_column(header, s, path), s) for s in symbols]
        if not columns:
            raise InputError(f"{path}: no ticker columns next to '{date_col}'")

    cells: dict[tuple[pd.Timestamp, str], float] = {}
    first_line: dict[tuple[pd.Timestamp, str], int] = {}
    dates, found = set(), set()
    repeats = blanks = 0
    for line, row in rows:
        where = f"{path}, line {line}"
        day = _parse_date(row[date_at], where, date_format)
        dates.add(day)
        if layout == "long":
            symbol = row[symbol_at]
            if not symbol:
                raise InputError(f"{where}: the symbol is blank")
            pairs = [(value_at, symbol)]
        else:
            pairs = columns
        for at, symbol in pairs:
            found.add(symbol)
            if symbols and layout == "long" and symbol not in symbols:
                continue
            if row[at] == "":
                blanks += 1
                continue
            value = _parse_number(row[at], where, f"{what} for {symbol}", thousands)
            if layout == "returns":
                if value < -1:
                    raise InputError(
                        f"{where}: return {value} for {symbol} is below -1 (-100%). "
                        "Returns must be fractions, so 2% is 0.02"
                    )
            elif value <= 0:
                raise InputError(f"{where}: price {row[at]} for {symbol} is not positive")
            key = (day, symbol)
            if key in cells:
                if cells[key] != value:
                    raise InputError(
                        f"{where}: {symbol} on {day.date()} has two different values, "
                        f"{cells[key]} on line {first_line[key]} and {value} here"
                    )
                repeats += 1
            else:
                cells[key], first_line[key] = value, line

    if symbols:
        unknown = [s for s in symbols if s not in found]
        if unknown:
            raise InputError(f"{path}: no data for {', '.join(unknown)}")
        order = list(symbols)
    elif layout == "long":
        order = sorted(found)
    else:
        order = [c for _, c in columns]
    return cells, sorted(dates), order, repeats, blanks


# --------------------------------------------------------------- cleaning


def _iso(day: pd.Timestamp) -> str:
    return day.date().isoformat()


def find_possible_corporate_actions(returns: pd.DataFrame, starts: list) -> list[dict]:
    """Flag large drops. See the thresholds at the top of this file."""
    flags = []
    enough_peers = returns.shape[1] >= MIN_PEERS
    for start, (end, row) in zip(starts, returns.iterrows()):
        median = statistics.median(row) if enough_peers else None
        for symbol, r in row.items():
            reasons = []
            if r <= ABSOLUTE_DROP:
                reasons.append("large drop")
            if median is not None and r - median <= RELATIVE_DROP:
                reasons.append("large drop versus the other tickers")
            if reasons:
                flags.append(
                    {
                        "symbol": symbol,
                        "start": _iso(start) if start is not None else None,
                        "end": _iso(end),
                        "return": float(r),
                        "median_return": None if median is None else float(median),
                        "reason": "; ".join(reasons),
                    }
                )
    return sorted(flags, key=lambda f: (f["symbol"], f["end"]))


def prepare(
    path: str | Path,
    layout: str = "long",
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    value_col: str = "close",
    date_format: str | None = None,
    thousands: str | None = None,
    symbols: list[str] | None = None,
    name: str | None = None,
) -> Prepared:
    """Turn a price or return file into clean simple returns.

    layout: "long" (one row per symbol and date), "wide" (one column per
    ticker), "returns" (wide, already returns) or "series" (one price column).
    """
    if layout not in LAYOUTS:
        raise InputError(f"unknown layout '{layout}'. Choose from {', '.join(LAYOUTS)}")
    if thousands is not None and (len(thousands) != 1 or thousands in ".+-0123456789"):
        raise InputError("the thousands separator must be one character, such as ','")
    if symbols is not None:
        if layout == "series":
            raise InputError("a single series has no symbols to select")
        if len(set(symbols)) != len(symbols):
            raise InputError("a symbol is selected twice")

    cells, dates, order, repeats, blanks = _read_cells(
        path, layout, date_col, symbol_col, value_col, date_format, thousands, symbols, name
    )
    table = pd.DataFrame(np.nan, index=pd.DatetimeIndex(dates, name="date"), columns=order)
    row_of = {day: i for i, day in enumerate(dates)}
    column_of = {symbol: j for j, symbol in enumerate(order)}
    values = table.to_numpy(copy=True)
    for (day, symbol), value in cells.items():
        values[row_of[day], column_of[symbol]] = value

    missing = np.isnan(values)
    missing_count = missing.sum(axis=1)
    removed = []
    for i in np.flatnonzero(missing_count):
        removed.append(
            {
                "date": _iso(dates[i]),
                "missing": int(missing_count[i]),
                "probably_incomplete": bool(missing_count[i] > len(order) / 2),
                "missing_symbols": [order[j] for j in np.flatnonzero(missing[i])],
            }
        )
    keep = np.flatnonzero(missing_count == 0)
    kept_dates = [dates[i] for i in keep]
    kept = values[keep]

    needed = 1 if layout == "returns" else 2
    if len(kept) < needed:
        raise InputError(
            f"{path}: only {len(kept)} dates have a value for every selected ticker, "
            f"at least {needed} needed"
        )

    spans = []
    if layout == "returns":
        # A removed row loses its own return, but the next one does not span it.
        result, ends = kept, kept_dates
        starts = [None, *kept_dates[:-1]]
    else:
        result, ends = kept[1:] / kept[:-1] - 1, kept_dates[1:]
        starts = kept_dates[:-1]
    removed_days = [pd.Timestamp(r["date"]) for r in removed]
    for start, end in zip(starts, ends):
        if start is None:
            continue
        inside = [] if layout == "returns" else [_iso(d) for d in removed_days if start < d < end]
        days = (end - start).days
        if inside or days > LONG_GAP_DAYS:
            spans.append(
                {
                    "start": _iso(start),
                    "end": _iso(end),
                    "calendar_days": days,
                    "removed_dates": inside,
                }
            )

    returns = pd.DataFrame(result, index=pd.DatetimeIndex(ends, name="date"), columns=order)
    quality = {
        "source": Path(path).name,
        "layout": layout,
        "symbols": order,
        "dates_in_file": len(dates),
        "dates_used": len(kept_dates),
        "returns_per_symbol": len(returns),
        "first_return": _iso(ends[0]),
        "last_return": _iso(ends[-1]),
        "identical_duplicates_ignored": repeats,
        "blank_values": blanks,
        "removed_dates": removed,
        "long_or_spanning_returns": spans,
        "possible_corporate_actions": find_possible_corporate_actions(returns, starts),
        "corporate_action_note": CORPORATE_ACTION_NOTE,
    }
    return Prepared(returns, quality)


# ------------------------------------------------- files used by the commands


def write_returns(returns: pd.DataFrame, path: str | Path) -> None:
    """Write returns so that reading them back gives exactly the same numbers."""
    returns.to_csv(path, date_format="%Y-%m-%d", lineterminator="\n")


def read_returns(path: str | Path, date_col: str = "date") -> pd.DataFrame:
    """Read a clean returns file, such as the one written by `prepare`."""
    prepared = prepare(path, "returns", date_col=date_col)
    if prepared.quality["removed_dates"]:
        first = prepared.quality["removed_dates"][0]["date"]
        raise InputError(f"{path}: returns are missing on {first}. Run `otstress prepare` first")
    return prepared.returns


def read_weights(path: str | Path, symbols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Read a CSV of symbol and weight. Return weights in order, and warnings."""
    header, rows = _read_table(path)
    symbol_at, weight_at = _column(header, "symbol", path), _column(header, "weight", path)
    weights: dict[str, float] = {}
    for line, row in rows:
        symbol = row[symbol_at]
        where = f"{path}, line {line}"
        if not symbol:
            raise InputError(f"{where}: the symbol is blank")
        if symbol in weights:
            raise InputError(f"{where}: {symbol} appears twice")
        weights[symbol] = _parse_number(row[weight_at], where, f"weight for {symbol}", None)
    unknown = [s for s in weights if s not in symbols]
    if unknown:
        raise InputError(f"{path}: symbols not in the returns: {', '.join(unknown)}")
    absent = [s for s in symbols if s not in weights]
    if absent:
        raise InputError(
            f"{path}: no weight for {', '.join(absent)}. Give a weight of 0 to leave a symbol out"
        )
    ordered = np.array([weights[s] for s in symbols])
    return ordered, weight_warnings(ordered)


def weight_warnings(weights: np.ndarray) -> list[str]:
    total = math.fsum(weights)
    if abs(total - 1) > 1e-6:
        return [f"weights sum to {total:.6g}, not 1. They were not rescaled"]
    return []


def write_json(content: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, allow_nan=False)
        f.write("\n")


def read_quality(path: str | Path, returns: pd.DataFrame) -> dict:
    """Read a quality report and check that it describes these returns."""
    try:
        with open(path, encoding="utf-8") as f:
            quality = json.load(f)
        matches = (
            quality["symbols"] == [str(c) for c in returns.columns]
            and quality["returns_per_symbol"] == len(returns)
            and quality["last_return"] == _iso(returns.index[-1])
        )
    except (KeyError, TypeError, ValueError):
        raise InputError(f"{path}: not a quality report written by `otstress prepare`") from None
    if not matches:
        raise InputError(f"{path}: this quality report belongs to different returns")
    return quality


def quality_summary(quality: dict, limit: int = 10) -> str:
    """A short readable version of the quality report."""

    def listing(title, items, describe):
        if not items:
            return [f"{title}: none"]
        lines = [f"{title}: {len(items)}"]
        lines += [f"  {describe(item)}" for item in items[:limit]]
        if len(items) > limit:
            lines.append(f"  ... and {len(items) - limit} more in the JSON report")
        return lines

    incomplete = [r for r in quality["removed_dates"] if r["probably_incomplete"]]
    partial = [r for r in quality["removed_dates"] if not r["probably_incomplete"]]
    total = len(quality["symbols"])
    lines = [
        f"{quality['returns_per_symbol']} returns x {total} "
        f"ticker{'s' if total != 1 else ''}, "
        f"{quality['first_return']} to {quality['last_return']}",
        f"Dates used: {quality['dates_used']} of {quality['dates_in_file']}",
    ]
    if quality["identical_duplicates_ignored"]:
        lines.append(f"Identical duplicates ignored: {quality['identical_duplicates_ignored']}")
    lines += listing(
        "Dates removed, probably incomplete data",
        incomplete,
        lambda r: f"{r['date']}  {r['missing']} of {total} missing",
    )
    lines += listing(
        "Dates removed, some tickers missing",
        partial,
        lambda r: f"{r['date']}  missing {', '.join(r['missing_symbols'])}",
    )
    lines += listing(
        f"Returns over a removed date or more than {LONG_GAP_DAYS} days",
        quality["long_or_spanning_returns"],
        lambda s: (
            f"{s['start']} to {s['end']}  {s['calendar_days']} days"
            + (f", {len(s['removed_dates'])} removed" if s["removed_dates"] else "")
        ),
    )
    lines += listing(
        "Possible corporate actions to check",
        quality["possible_corporate_actions"],
        lambda f: f"{f['symbol']}  {f['end']}  {f['return']:+.1%}  {f['reason']}",
    )
    lines.append(quality["corporate_action_note"])
    return "\n".join(lines)
