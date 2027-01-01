"""A single HTML file with charts, tables and limitations. It works offline.

Every name and message read from a file goes through `_text`, which escapes it.
"""

from __future__ import annotations

import base64
import html
import io
import math
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure

from . import __version__, core
from .calibrate import LIMITATION, Calibration, calibrate
from .errors import InputError

LIMITATIONS = (
    "Results cover linear portfolios, one-period returns and fixed weights.",
    "The tool measures sensitivity to changes in the distribution. It does not forecast losses "
    "or give their probability.",
    "The result depends on the chosen order p, scales, bounds and radius.",
    "A short history leaves few days in the tail, so the CVaR of the data is itself uncertain.",
    "Corporate actions are flagged but not adjusted. They can look like losses.",
    core.NOT_UNIQUE_NOTE,
    "This is not investment advice or a regulatory capital figure.",
)

BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAX_BARS = 25
WORST_DAYS = 10

STYLE = """
body { margin: 0; background: #f9f9f9; color: #191919;
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 40px 0 8px; }
.muted { color: #666; }
.card { background: #fff; border: 1px solid rgba(11,11,11,.1); border-radius: 8px;
  padding: 16px; margin: 12px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
.tiles .card { margin: 0; }
.tiles b { display: block; font-size: 26px; font-weight: 600; }
img { display: block; width: 100%; height: auto; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: right; padding: 5px 10px; border-bottom: 1px solid #e7e7e7;
  font-variant-numeric: tabular-nums; white-space: nowrap; }
th { color: #666; font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
summary { cursor: pointer; }
"""


@dataclass
class ReportResults:
    """The numbers shown in the report."""

    breach: core.Breach
    worst: core.WorstCase
    calibration: Calibration | None
    calibration_problem: str | None
    radii: np.ndarray
    curve: np.ndarray


def _text(value) -> str:
    return html.escape(str(value), quote=True)


def _percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def _table(header: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_text(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{_text(c)}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _details(title: str, content: str) -> str:
    return f"<details><summary>{_text(title)}</summary>{content}</details>"


# ----------------------------------------------------------------- numbers


def compute(
    test: core.StressTest, limit: float, radius: float | None = None, seed: int = 1
) -> ReportResults:
    breach = test.breach(limit)
    calibration, problem = None, None
    try:
        calibration = calibrate(test, seed=seed)
    except InputError as error:
        problem = str(error)
    suggested = calibration.epsilon if calibration else 0.0
    if not math.isfinite(suggested):
        suggested = 0.0
    if radius is None:
        radius = breach.epsilon if breach.status != "unreachable" else suggested
    worst = test.worst(radius)

    end = 1.25 * max(radius, suggested, breach.epsilon if breach.status == "reached" else 0.0)
    if end == 0:
        # Nothing to aim at: show the range that adds about one CVaR.
        size = max(abs(test.cvar), test.volatility)
        end = test.beta ** (1 / test.p) * size / test.dual_norm if size and test.dual_norm else 1.0
    radii = np.linspace(0, end, 51)
    return ReportResults(breach, worst, calibration, problem, radii, test.sweep(radii))


# ------------------------------------------------------------------ charts


def _figure(height: float):
    figure = Figure(figsize=(8, height), layout="constrained")
    FigureCanvasSVG(figure)
    axes = figure.add_subplot()
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.tick_params(length=0, colors=MUTED, labelsize=10)
    axes.set_axisbelow(True)
    return figure, axes


def _image(figure: Figure, description: str) -> str:
    buffer = io.BytesIO()
    # Text becomes outlines, so the file needs no fonts. The fixed salt and the
    # missing date make the same input give the same file.
    with matplotlib.rc_context({"svg.fonttype": "path", "svg.hashsalt": "otstress"}):
        figure.savefig(buffer, format="svg", metadata={"Date": None})
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{_text(description)}" src="data:image/svg+xml;base64,{data}">'


def _curve_chart(test: core.StressTest, results: ReportResults) -> str:
    figure, axes = _figure(3.8)
    limit = results.breach.limit
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.axhline(limit, color=MUTED, linewidth=1.5, dashes=(4, 2.7))
    axes.annotate(
        f"Limit {_percent(limit)}",
        (0, limit),
        xytext=(4, 5),
        textcoords="offset points",
        color=MUTED,
        fontsize=10,
    )
    axes.plot(results.radii, results.curve, color=BLUE, linewidth=2, solid_capstyle="round")
    points = [(0.0, test.cvar, f"Data {_percent(test.cvar)}", (8, -14), "left")]
    if results.breach.status == "reached":
        radius = results.breach.epsilon
        points.append((radius, limit, f"Breach at radius {radius:.3g}", (8, -16), "left"))
    for x, y, label, offset, side in points:
        axes.plot(x, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
        axes.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color=INK,
            fontsize=10,
            ha=side,
        )
    low, high = min(results.curve.min(), limit), max(results.curve.max(), limit)
    margin = 0.1 * (high - low) or 0.01
    axes.set_ylim(low - 2 * margin, high + margin)  # room for the label under the first point
    axes.set_xlim(-0.01 * results.radii[-1], results.radii[-1] * 1.02)
    axes.yaxis.set_major_formatter(lambda value, _: f"{100 * value:.3g}%")
    axes.set_xlabel("Radius", color=MUTED, fontsize=10)
    figure.suptitle(
        "Worst-case CVaR by radius", x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold"
    )
    return _image(figure, "Line chart of worst-case CVaR against the radius, with the limit")


def _share_chart(worst: core.WorstCase) -> str:
    # Largest effects first, whichever sign they have.
    order = worst.contributions.abs().sort_values(ascending=False, kind="stable").index
    shown = worst.contributions[order[:MAX_BARS]].sort_values(kind="stable")
    figure, axes = _figure(1.1 + 0.27 * len(shown))
    axes.grid(axis="x", color=GRID, linewidth=1)
    positions = np.arange(len(shown))
    axes.barh(positions, shown.to_numpy(), height=0.66, color=BLUE)
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set_yticks(positions)
    # parse_math=False: a symbol such as "$A$" is a name, not a formula.
    axes.set_yticklabels(list(shown.index), color=INK, parse_math=False)
    axes.xaxis.set_major_formatter(lambda value, _: f"{100 * value:.3g}%")
    top = len(shown) - 1
    axes.annotate(
        _percent(shown.iloc[top]),
        (max(shown.iloc[top], 0), top),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=10,
    )
    axes.margins(x=0.1, y=0.01)
    title = "Contribution to the worst-case CVaR"
    if len(shown) < len(order):
        title += f", {len(shown)} largest of {len(order)}"
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    return _image(figure, "Bar chart of each asset's contribution to the worst-case CVaR")


# ---------------------------------------------------------------- sections


def _quality_section(quality: dict | None) -> str:
    if quality is None:
        return (
            "<p>No data-quality report was found next to the returns. "
            "<code>otstress prepare</code> writes one.</p>"
        )
    removed = quality["removed_dates"]
    incomplete = [r for r in removed if r["probably_incomplete"]]
    spans, flags = quality["long_or_spanning_returns"], quality["possible_corporate_actions"]
    total = len(quality["symbols"])
    parts = [
        f"<p>Source: {_text(quality['source'])}. {_text(quality['dates_used'])} of "
        f"{_text(quality['dates_in_file'])} dates used.</p>",
        "<ul>",
        f"<li>{len(incomplete)} dates removed as probably incomplete, and "
        f"{len(removed) - len(incomplete)} because some tickers were missing.</li>",
        f"<li>{len(spans)} returns span a removed date or more than four calendar days.</li>",
        f"<li>{len(flags)} price drops to check as possible corporate actions. "
        f"{_text(quality['corporate_action_note'])}</li>",
        "</ul>",
    ]
    if removed:
        rows = [
            [
                r["date"],
                f"{r['missing']} of {total}",
                "probably incomplete" if r["probably_incomplete"] else "some missing",
            ]
            for r in removed
        ]
        parts.append(_details("Removed dates", _table(["Date", "Tickers missing", "Reason"], rows)))
    if spans:
        rows = [[s["end"], s["start"], s["calendar_days"], len(s["removed_dates"])] for s in spans]
        header = ["Return to", "From", "Calendar days", "Removed dates inside"]
        parts.append(_details("Long or spanning returns", _table(header, rows)))
    if flags:
        rows = [[f["symbol"], f["end"], _percent(f["return"]), f["reason"]] for f in flags]
        header = ["Symbol", "Date", "Return", "Reason"]
        parts.append(_details("Possible corporate actions", _table(header, rows)))
    return "".join(parts)


def _breach_sentence(test: core.StressTest, results: ReportResults) -> str:
    breach = results.breach
    limit = _percent(breach.limit)
    if breach.status == "already_breached":
        return f"The CVaR of the data, {_percent(test.cvar)}, already reaches the {limit} limit."
    if breach.status == "unreachable":
        return (
            f"The {limit} limit cannot be reached. With every position at its bound the loss is "
            f"{_percent(test.corner_loss)}."
        )
    return (
        f"The smallest radius that reaches the {limit} limit is {breach.epsilon:.4g}. "
        + test.explain(test.worst(breach.epsilon))
    )


def _worst_days(test: core.StressTest, worst: core.WorstCase) -> str:
    tail = worst.scenarios[worst.scenarios["in_tail"]]
    shifted = tail[test.symbols].to_numpy()
    before = dict(zip(test.labels, test.losses))
    rows = []
    after = -shifted @ test.weights
    for k in np.argsort(-after, kind="stable")[:WORST_DAYS]:
        row = tail.iloc[k]
        parts = -shifted[k] * test.weights
        largest = int(np.argmax(parts))
        rows.append(
            [
                row["source"].date().isoformat()
                if isinstance(row["source"], pd.Timestamp)
                else row["source"],
                _percent(row["probability"], 3),
                _percent(before[row["source"]]),
                _percent(after[k]),
                f"{test.symbols[largest]} ({_percent(shifted[k][largest])})",
            ]
        )
    header = ["Source date", "Probability", "Loss in data", "After shift"]
    return _table([*header, "Largest loss from"], rows)


def build_report(
    test: core.StressTest,
    limit: float,
    *,
    radius: float | None = None,
    quality: dict | None = None,
    title: str = "Portfolio stress test",
    seed: int = 1,
) -> str:
    """Return the report as one HTML page."""
    results = compute(test, limit, radius, seed)
    worst = results.worst
    volatility = test.worst_volatility(worst.epsilon)
    level = f"{100 * (1 - test.beta):.6g}%"

    def bounds(values):
        low, high = values.min(), values.max()
        shown = [("none" if math.isinf(v) else _percent(v)) for v in (low, high)]
        return shown[0] if low == high else f"{shown[0]} to {shown[1]}"

    settings = [
        ["CVaR level", f"{level} (beta = {test.beta:g})"],
        ["Wasserstein order p", test.p],
        ["Scales", test.scale_name],
        ["Return floor", bounds(test.lower)],
        ["Return cap", bounds(test.upper)],
        ["Radius shown in detail", f"{worst.epsilon:.6g}"],
        ["Scenarios", len(test.returns)],
        ["Assets", len(test.symbols)],
        ["Weights sum to", f"{math.fsum(test.weights):.6g}"],
    ]
    tiles = [
        (f"{level} CVaR of the data", _percent(test.cvar)),
        (f"Worst case at radius {worst.epsilon:.3g}", _percent(worst.cvar)),
        (
            f"Radius that reaches {_percent(limit)}",
            {"reached": f"{results.breach.epsilon:.3g}", "already_breached": "0"}.get(
                results.breach.status, "Not reachable"
            ),
        ),
    ]
    tile_html = "".join(
        f'<div class="card"><span class="muted">{_text(name)}</span><b>{_text(value)}</b></div>'
        for name, value in tiles
    )

    if volatility is None:
        volatility_text = f"Worst-case volatility is {core.VOLATILITY_P1_REASON}."
    else:
        volatility_text = (
            f"Volatility is {_percent(test.volatility)} in the data and at most "
            f"{_percent(volatility)} at this radius. {core.VOLATILITY_BOUND_NOTE}"
        )

    found = results.calibration
    if found is None:
        calibration = f"<p>{_text(results.calibration_problem)}</p>"
    else:
        shown = f"{found.epsilon:.4g}" if math.isfinite(found.epsilon) else "none within the bounds"
        calibration = (
            f"<p>Suggested radius: <strong>{_text(shown)}</strong>. Its worst-case CVaR equals an "
            f"approximate upper bound of {_percent(found.cvar_upper)} on the true CVaR "
            f"(nominal level {found.level:g}, {found.resamples} resamples).</p>"
            f"<p><strong>Limitation.</strong> {_text(LIMITATION)}</p>"
        )

    positive = worst.cvar > 0
    share_header = ["Symbol", "Weight", "Contribution", "Share", "Average move"]
    shares = [
        [
            symbol,
            f"{weight:.4g}",
            _percent(value, 3),
            _percent(value / worst.cvar, 1) if positive else "n/a",
            _percent(move, 2),
        ]
        for symbol, weight, value, move in sorted(
            zip(test.symbols, test.weights, worst.contributions, worst.average_moves),
            key=lambda row: -row[2],
        )
    ]
    curve = [[f"{r:.4g}", _percent(v, 3)] for r, v in zip(results.radii[::5], results.curve[::5])]
    limits = "".join(f"<li>{_text(item)}</li>" for item in LIMITATIONS)
    dates = ""
    if isinstance(test.labels[0], pd.Timestamp):
        dates = f", {test.labels[0].date()} to {test.labels[-1].date()}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
  content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{_text(title)}</title>
<style>{STYLE}</style>
</head>
<body>
<main>
<h1>{_text(title)}</h1>
<p class="muted">{len(test.returns)} scenarios, {len(test.symbols)} assets{dates}</p>
<div class="tiles">{tile_html}</div>

<h2>How far is the limit?</h2>
<p>{_text(_breach_sentence(test, results))}</p>
<div class="card">{_curve_chart(test, results)}</div>
{_details("Curve as a table", _table(["Radius", "Worst-case CVaR"], curve))}

<h2>Where the loss comes from</h2>
<p>At radius {worst.epsilon:.4g}. {_text(test.explain(worst))}</p>
<div class="card">{_share_chart(worst)}</div>
{_details("All assets", _table(share_header, shares))}

<h2>Worst shifted days</h2>
<p>The days with the largest losses after the shift, at radius {worst.epsilon:.4g}.</p>
{_worst_days(test, worst)}

<h2>Volatility</h2>
<p>{_text(volatility_text)}</p>

<h2>Choosing a radius</h2>
{calibration}

<h2>Portfolio and settings</h2>
{_table(["Setting", "Value"], settings)}

<h2>Data quality</h2>
{_quality_section(quality)}

<h2>Limitations</h2>
<ul>{limits}</ul>
<p class="muted">Made with otstress {_text(__version__)}.</p>
</main>
</body>
</html>
"""
