# User guide

The README has a five-minute example. This page explains the choices behind it.

## Preparing data

`otstress prepare` reads four layouts:

| Layout | Contents |
|---|---|
| `long` | One row per symbol and date, with a price |
| `wide` | A date column and one price column per ticker |
| `returns` | Like `wide`, but already simple returns, so 2% is 0.02 |
| `series` | A date column and one price column |

It follows strict rules, because a wrong return is worse than an error.

- **Dates are ISO** (`2026-01-31`) unless you give `--date-format`. It never guesses between
  day-first and month-first.
- **Numbers with thousands separators** need `--thousands ,`.
- **Returns are simple returns**, `close / previous close - 1`. A portfolio's return is the weighted
  sum of simple returns, but not of log returns.
- **It stops** on zero, negative or non-numeric prices, and on two different prices for one date.
- **Gaps are never filled.** Dates with more than half the tickers missing are removed and reported
  as probably incomplete. Then only dates with a price for every ticker are kept.
- **Long returns are reported**: any that span a removed date or more than four calendar days.
- **Possible corporate actions are reported**: a drop of 10% or more, or one at least 5 points worse
  than the median of five or more tickers over the same dates. Small bonus issues can be missed.
  Nothing is adjusted.

Check the flagged drops before trusting a result. An unadjusted bonus issue looks like a crash.

## Settings

Every command states these.

**Confidence.** `--confidence 0.95` means the mean of the worst 5% of probability. If 5% of the
scenarios is not a whole number, the scenario on the boundary counts in part.

**Order `p`.** This decides how a move is priced, and it changes how results read.

- With `p = 2` (the default), many small moves are cheaper than one large move. The shift spreads
  over all positions. With unit scales it is in proportion to weight.
- With `p = 1`, cost grows in proportion to the move. With unit scales and no binding bounds, the
  whole shift goes to the largest positions and the others do not move.

Radii for different `p` are not comparable.

**Scales.** With `--scale unit`, a one-point move costs the same for every asset. With `--scale vol`
a move is measured in units of that asset's volatility, so volatile assets move further. The radius
is then in those units too.

**Floor and cap.** `--floor` and `--cap` bound each asset's return. The default floor is −1, because
a stock cannot lose more than 100%, and there is no cap. Use `none` to remove a bound. Every observed
return must lie inside the bounds. From Python, each asset can have its own.

## Reading a radius

A radius such as 0.0144 means little by itself. Each command translates it into the average extra
move of the assets on the tail days. Use that sentence to judge whether a scenario is plausible.

`breach` has three answers: a radius, 0 if the data already reaches the limit, or "cannot be
reached" if the loss stays below the limit even with every position at its bound.

`calibrate` suggests a radius from sampling error alone. It is approximate and tends to be too small,
most of all when volatile days cluster. See the [coverage table](benchmarks.md#coverage). Do not use
it for weights that were chosen on the same data.

## Output files

`scenarios` writes one row per piece of probability:

| Column | Meaning |
|---|---|
| `source` | Date of the scenario in the data |
| `probability` | Probability of this piece |
| `in_tail` | Whether it belongs to the tail that makes up the CVaR |
| `moved` | Whether its returns differ from the data |
| one per asset | The return after the shift |

One date can appear twice, with a moved and an unmoved piece. The contributions file splits the
worst-case CVaR by asset. A share can be negative if a position gains in the tail. The
distribution is not always unique, especially for `p = 1`: other scenarios and shares can give the
same CVaR.

## Python

`StressTest` takes the same settings and has the methods `worst`, `breach`, `sweep`,
`worst_volatility` and `explain`. `prepare`, `calibrate`, `compare` and `build_report` match the
commands. Bad input raises `InputError`.
