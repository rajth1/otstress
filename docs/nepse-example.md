# Example: the NEPSE index

This example uses daily closes of the Nepal Stock Exchange index from 2 May 2019 to 28 April 2026,
in `data/nepse_index.csv`. It treats the index as a single asset. Run the commands from the
repository folder.

## Prepare

```bash
otstress prepare data/nepse_index.csv --layout series --name NEPSE --out nepse.csv
```

```text
1583 returns x 1 ticker, 2019-05-05 to 2026-04-28
Returns over a removed date or more than 4 days: 26
  2020-03-22 to 2020-05-12  51 days
  2020-05-13 to 2020-06-29  47 days
```

Two returns in 2020 cover weeks, not days. They are kept, but they are not daily returns.

## How far is a 5% tail loss?

```bash
otstress breach nepse.csv --limit 0.05
```

```text
CVaR of the data: 2.9721%. Limit: 5.0000%
Breach radius: 0.00453447
On the tail days (the worst 5% of probability), the asset falls 2.03 percentage points further on average.
```

With one asset and no binding bounds, this is simple arithmetic: 2.97% plus 2.03 points is 5%. The
radius is the cost of that shift, `sqrt(0.05) × 0.0203`. The method earns its keep with several
assets, where it also decides which ones move.

## The same limit with `p = 1`

```bash
otstress breach nepse.csv --limit 0.05 --p 1
```

```text
Breach radius: 0.00101394
```

The shift is the same but its price is not, so the radius differs. Never compare radii across
different `p`.

## What does sampling error alone suggest?

```bash
otstress calibrate nepse.csv
```

```text
Approximate upper bound, nominal 0.9: 3.3318%
Suggested radius: 0.000804187
```

This radius is approximate and tends to be too small. Index returns have calm and stormy periods, the
case in which the [coverage study](benchmarks.md#coverage) found the weakest coverage, 70% at a
nominal 90%. Even so, the limit is well outside this radius: reaching 5% takes a shift about 5.6 times
as large. That compares distances. It is not a probability.

## Report

```bash
otstress report nepse.csv --limit 0.05 --title "NEPSE index" --out nepse.html
```
