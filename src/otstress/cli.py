"""Stress-test a portfolio with optimal transport."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, core, data
from .calibrate import LIMITATION, calibrate
from .errors import InputError
from .report import build_report

DEFAULT_RADII = "0,0.0025,0.005,0.01,0.02,0.03"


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


# ------------------------------------------------- options shared by commands


def _bound(text: str) -> float | None:
    """A return such as -0.5, or 'none' for no bound."""
    return None if text.lower() == "none" else float(text)


def _add_portfolio(p, many: bool = False) -> None:
    p.add_argument("returns", help="returns file written by `otstress prepare`")
    p.add_argument(
        "--weights",
        nargs="+" if many else None,
        metavar="FILE",
        help="CSV with the columns symbol and weight" + (", one per portfolio" if many else ""),
    )
    p.add_argument("--equal-weights", action="store_true", help="give every asset the same weight")
    p.add_argument("--confidence", type=float, default=0.95, help="CVaR level, default 0.95")
    p.add_argument("--p", type=int, choices=(1, 2), default=2, help="Wasserstein order")
    p.add_argument("--scale", choices=("unit", "vol"), default="unit")
    p.add_argument(
        "--floor", type=_bound, default=-1.0, help="lowest possible return, default -1, or none"
    )
    p.add_argument("--cap", type=_bound, help="highest possible return, default none")
    p.add_argument("--json", action="store_true", help="print exact numbers as JSON")


def _settings(args) -> dict:
    return {
        "beta": core.beta_from_confidence(args.confidence),
        "p": args.p,
        "scale": args.scale,
        "lower": -math.inf if args.floor is None else args.floor,
        "upper": math.inf if args.cap is None else args.cap,
    }


def _load(args) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the returns and one set of weights."""
    returns = data.read_returns(args.returns)
    d = returns.shape[1]
    if args.weights and args.equal_weights:
        raise InputError("use either --weights or --equal-weights, not both")
    if args.weights:
        weights, warnings = data.read_weights(args.weights, list(returns.columns))
        _warn(warnings)
    elif args.equal_weights or d == 1:
        weights = np.full(d, 1 / d)
    else:
        raise InputError("give the portfolio with --weights FILE or --equal-weights")
    return returns, weights


def _warn(warnings: list[str]) -> None:
    for warning in warnings:
        print(f"otstress: warning: {warning}", file=sys.stderr)


def _finite(value: float) -> float | None:
    """JSON has no infinity, so it becomes null."""
    return float(value) if math.isfinite(value) else None


def _describe(test: core.StressTest) -> dict:
    """The settings that every command states."""
    return {
        "confidence": round(1 - test.beta, 12),
        "beta": test.beta,
        "p": test.p,
        "scale": test.scale_name,
        "scale_values": dict(zip(test.symbols, map(float, test.scale))),
        "lower": dict(zip(test.symbols, map(_finite, test.lower))),
        "upper": dict(zip(test.symbols, map(_finite, test.upper))),
        "weights": dict(zip(test.symbols, map(float, test.weights))),
        "scenarios": len(test.returns),
        "assets": len(test.symbols),
    }


def _settings_line(args, test: core.StressTest) -> str:
    floor = "none" if args.floor is None else f"{args.floor:.4g}"
    cap = "none" if args.cap is None else f"{args.cap:.4g}"
    scale = "unit scales" if args.scale == "unit" else "volatility scales"
    return (
        f"{len(test.returns)} scenarios, {len(test.symbols)} asset"
        f"{'s' if len(test.symbols) != 1 else ''}. "
        f"CVaR level {args.confidence:g} (beta = {test.beta:g}), p = {test.p}, {scale}, "
        f"return floor {floor}, cap {cap}"
    )


def _percent(value: float) -> str:
    return f"{value:.4%}"


def _print_json(content: dict) -> None:
    print(json.dumps(content, indent=2, allow_nan=False))


# ------------------------------------------------------------------- commands


def _add_worst(commands) -> None:
    p = commands.add_parser("worst", help="worst-case CVaR and volatility at a radius")
    _add_portfolio(p)
    p.add_argument("--radius", type=float, required=True)
    p.set_defaults(run=_run_worst)


def _run_worst(args) -> int:
    returns, weights = _load(args)
    test = core.StressTest(returns, weights, **_settings(args))
    worst = test.worst(args.radius)
    volatility = test.worst_volatility(args.radius)
    if args.json:
        _print_json(
            {
                "settings": _describe(test),
                "radius": worst.epsilon,
                "status": worst.status,
                "cvar": test.cvar,
                "worst_cvar": worst.cvar,
                "worst_cvar_upper_bound": worst.cvar_upper_bound,
                "worst_cvar_without_bounds": worst.uncapped_cvar,
                "volatility": test.volatility,
                "worst_volatility_upper_bound": volatility,
                "worst_volatility_note": core.VOLATILITY_P1_REASON
                if volatility is None
                else core.VOLATILITY_BOUND_NOTE,
                "explanation": test.explain(worst),
            }
        )
        return 0
    print(_settings_line(args, test))
    print(f"Radius {worst.epsilon:g}. {test.explain(worst)}\n")
    print(f"{'':<22}{'data':>12}{'worst case':>14}")
    print(f"{'CVaR':<22}{_percent(test.cvar):>12}{_percent(worst.cvar):>14}")
    if volatility is None:
        print(f"{'Volatility':<22}{_percent(test.volatility):>12}{'n/a':>14}")
        print(f"\nWorst-case volatility is {core.VOLATILITY_P1_REASON}.")
    else:
        print(f"{'Volatility':<22}{_percent(test.volatility):>12}{_percent(volatility):>14}")
        print(f"\nVolatility: {core.VOLATILITY_BOUND_NOTE}")
    return 0


def _add_breach(commands) -> None:
    p = commands.add_parser("breach", help="smallest radius that reaches a CVaR limit")
    _add_portfolio(p)
    p.add_argument("--limit", type=float, required=True, help="CVaR limit, 0.05 for a 5%% loss")
    p.set_defaults(run=_run_breach)


def _run_breach(args) -> int:
    returns, weights = _load(args)
    test = core.StressTest(returns, weights, **_settings(args))
    breach = test.breach(args.limit)
    reached = breach.status == "reached"
    worst = test.worst(breach.epsilon) if reached else None
    if args.json:
        _print_json(
            {
                "settings": _describe(test),
                "limit": breach.limit,
                "status": breach.status,
                "radius": _finite(breach.epsilon),
                "cvar": test.cvar,
                "worst_cvar_at_radius": worst.cvar if worst else None,
                "largest_possible_loss": _finite(test.corner_loss),
                "explanation": test.explain(worst) if worst else None,
            }
        )
        return 0
    print(_settings_line(args, test))
    print(f"CVaR of the data: {_percent(test.cvar)}. Limit: {_percent(breach.limit)}\n")
    if reached:
        print(f"Breach radius: {breach.epsilon:.6g}")
        print(test.explain(worst))
    elif breach.status == "already_breached":
        print("Breach radius: 0. The data already reaches the limit.")
    else:
        print(
            f"The limit cannot be reached. With every position at its bound the loss is "
            f"{_percent(test.corner_loss)}."
        )
    return 0


def _add_calibrate(commands) -> None:
    p = commands.add_parser("calibrate", help="suggest a radius by resampling")
    _add_portfolio(p)
    p.add_argument(
        "--level", type=float, default=0.9, help="nominal level of the CVaR bound, default 0.9"
    )
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--block", type=int, help="mean block length, default n^(1/3)")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(run=_run_calibrate)


def _run_calibrate(args) -> int:
    returns, weights = _load(args)
    test = core.StressTest(returns, weights, **_settings(args))
    found = calibrate(
        test, level=args.level, resamples=args.resamples, mean_block=args.block, seed=args.seed
    )
    worst = test.worst(found.epsilon) if math.isfinite(found.epsilon) else None
    if args.json:
        _print_json(
            {
                "settings": _describe(test),
                "suggested_radius": _finite(found.epsilon),
                "status": found.status,
                "cvar": found.cvar,
                "cvar_upper_bound": found.cvar_upper,
                "standard_error": found.standard_error,
                "nominal_level": found.level,
                "resamples": found.resamples,
                "discarded": found.discarded,
                "mean_block": found.mean_block,
                "seed": found.seed,
                "explanation": test.explain(worst) if worst else None,
                "limitation": LIMITATION,
            }
        )
        return 0
    print(_settings_line(args, test))
    print(
        f"Stationary bootstrap: {found.resamples} resamples, mean block {found.mean_block}, "
        f"seed {found.seed}, {found.discarded} discarded\n"
    )
    print(f"CVaR of the data: {_percent(found.cvar)}")
    print(f"Approximate upper bound, nominal {found.level:.4g}: {_percent(found.cvar_upper)}")
    if worst:
        print(f"Suggested radius: {found.epsilon:.6g}")
        print(test.explain(worst))
    else:
        print("No radius reaches that bound, because of the limits on returns.")
    print(f"\nLimitation: {LIMITATION}")
    return 0


def _add_scenarios(commands) -> None:
    p = commands.add_parser("scenarios", help="write the shifted scenarios and each stock's share")
    _add_portfolio(p)
    size = p.add_mutually_exclusive_group(required=True)
    size.add_argument("--radius", type=float)
    size.add_argument("--limit", type=float, help="use the breach radius of this CVaR limit")
    p.add_argument("--out", default="scenarios.csv", help="where to write the scenarios")
    p.add_argument("--contributions", help="where to write each stock's share of the loss")
    p.set_defaults(run=_run_scenarios)


def _run_scenarios(args) -> int:
    returns, weights = _load(args)
    test = core.StressTest(returns, weights, **_settings(args))
    radius = args.radius
    if radius is None:
        breach = test.breach(args.limit)
        if breach.status == "unreachable":
            raise InputError(
                f"the limit {args.limit:g} cannot be reached: with every position at its bound "
                f"the loss is {test.corner_loss:g}"
            )
        radius = breach.epsilon
    worst = test.worst(radius)
    shares = contribution_table(test, worst)

    share_path = args.contributions or str(Path(args.out).with_suffix(".contributions.csv"))
    worst.scenarios.to_csv(args.out, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    shares.to_csv(share_path, index=False, lineterminator="\n")
    if args.json:
        _print_json(
            {
                "settings": _describe(test),
                "radius": worst.epsilon,
                "status": worst.status,
                "worst_cvar": worst.cvar,
                "transport_cost": worst.transport_cost,
                "contributions": dict(zip(shares["symbol"], shares["contribution"])),
                "average_moves": {k: float(v) for k, v in worst.average_moves.items()},
                "scenario_file": args.out,
                "contribution_file": share_path,
                "note": core.NOT_UNIQUE_NOTE,
            }
        )
        return 0
    print(_settings_line(args, test))
    print(f"Radius {worst.epsilon:.6g}. {test.explain(worst)}")
    print(f"Worst-case CVaR: {_percent(worst.cvar)}\n")
    print("Largest shares of the loss:")
    top = shares.sort_values("contribution", ascending=False, kind="stable").head(10)
    for row in top.itertuples():
        share = "" if math.isnan(row.share) else f"{row.share:>9.1%}"
        print(f"  {row.symbol:<12}{_percent(row.contribution):>10}{share}")
    print(f"\n{core.NOT_UNIQUE_NOTE}")
    print(f"Wrote {args.out} and {share_path}")
    return 0


def contribution_table(test: core.StressTest, worst: core.WorstCase) -> pd.DataFrame:
    """Each stock's part of the worst-case CVaR. The parts add up to it."""
    values = worst.contributions.to_numpy()
    share = values / worst.cvar if worst.cvar > 0 else np.full(len(values), np.nan)
    return pd.DataFrame(
        {
            "symbol": test.symbols,
            "weight": test.weights,
            "contribution": values,
            "share": share,
            "average_move": worst.average_moves.to_numpy(),
        }
    )


def _add_compare(commands) -> None:
    p = commands.add_parser("compare", help="several portfolios across a range of radii")
    _add_portfolio(p, many=True)
    p.add_argument(
        "--radii", default=DEFAULT_RADII, help=f"comma-separated radii, default {DEFAULT_RADII}"
    )
    p.add_argument("--limit", type=float, help="also find each portfolio's breach radius")
    p.add_argument("--out", help="where to write the table as CSV")
    p.set_defaults(run=_run_compare)


def parse_radii(text: str) -> list[float]:
    try:
        radii = [float(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise InputError(f"the radii '{text}' are not a comma-separated list of numbers") from None
    if not radii:
        raise InputError("give at least one radius")
    return radii


def _run_compare(args) -> int:
    returns = data.read_returns(args.returns)
    symbols = list(returns.columns)
    portfolios = {}
    for path in args.weights or []:
        name = Path(path).stem
        if name in portfolios:
            raise InputError(f"two weight files are called '{name}'")
        portfolios[name], warnings = data.read_weights(path, symbols)
        _warn([f"{name}: {w}" for w in warnings])
    if args.equal_weights:
        if "equal" in portfolios:
            raise InputError("a weight file is called 'equal', which clashes with --equal-weights")
        portfolios["equal"] = np.full(len(symbols), 1 / len(symbols))
    if not portfolios:
        raise InputError("give the portfolios with --weights FILE ... or --equal-weights")

    settings = _settings(args)
    table, breaches = core.compare(
        returns, portfolios, parse_radii(args.radii), limit=args.limit, **settings
    )
    if args.out:
        table.to_csv(args.out, lineterminator="\n")
    test = core.StressTest(returns, next(iter(portfolios.values())), **settings)
    if args.json:
        described = _describe(test)
        del described["weights"]
        _print_json(
            {
                "settings": described,
                "radii": [float(r) for r in table.index],
                "worst_cvar": {name: table[name].tolist() for name in table},
                "breach": breaches
                and {
                    name: {"limit": b.limit, "status": b.status, "radius": _finite(b.epsilon)}
                    for name, b in breaches.items()
                },
            }
        )
        return 0
    print(_settings_line(args, test))
    print("\nWorst-case CVaR by radius\n")
    width = max(12, *(len(name) + 2 for name in table))
    print(f"{'radius':<10}" + "".join(f"{name:>{width}}" for name in table))
    for radius, row in table.iterrows():
        print(f"{radius:<10g}" + "".join(f"{_percent(v):>{width}}" for v in row))
    if breaches:
        print(f"\nRadius that reaches a CVaR of {_percent(args.limit)}\n")
        for name, b in breaches.items():
            shown = f"{b.epsilon:.6g}" if b.status == "reached" else b.status.replace("_", " ")
            print(f"{name:<{width}}{shown}")
    if args.out:
        print(f"\nWrote {args.out}")
    return 0


def _add_report(commands) -> None:
    p = commands.add_parser("report", help="write an HTML report with charts")
    _add_portfolio(p)
    p.add_argument("--limit", type=float, required=True, help="CVaR limit, 0.05 for a 5%% loss")
    p.add_argument("--radius", type=float, help="radius shown in detail, default the breach radius")
    p.add_argument(
        "--quality", help="quality report from prepare, default the one next to the returns"
    )
    p.add_argument("--title", default="Portfolio stress test")
    p.add_argument("--seed", type=int, default=1, help="seed for the suggested radius")
    p.add_argument("--out", default="report.html")
    p.set_defaults(run=_run_report)


def _run_report(args) -> int:
    returns, weights = _load(args)
    beside = Path(args.returns).with_suffix(".quality.json")
    quality_path = args.quality or (beside if beside.exists() else None)
    quality = data.read_quality(quality_path, returns) if quality_path else None
    test = core.StressTest(returns, weights, **_settings(args))
    page = build_report(
        test, args.limit, radius=args.radius, quality=quality, title=args.title, seed=args.seed
    )
    Path(args.out).write_text(page, encoding="utf-8")
    if args.json:
        _print_json({"settings": _describe(test), "limit": args.limit, "report": args.out})
    else:
        print(_settings_line(args, test))
        print(f"Wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="otstress", description=__doc__)
    parser.add_argument("--version", action="version", version=f"otstress {__version__}")
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")
    for add in (
        _add_prepare,
        _add_calibrate,
        _add_worst,
        _add_breach,
        _add_scenarios,
        _add_compare,
        _add_report,
    ):
        add(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"otstress: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
