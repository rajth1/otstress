# otstress

`otstress` stress-tests a portfolio with optimal transport. It answers two questions:

- **Worst case.** How large can the tail loss get if the true return distribution is within a given
  distance of the data?
- **Reverse stress test.** What is the smallest such distance that breaks a risk limit, and which
  scenarios cause it?

The distance is the Wasserstein distance: the average size of the moves needed to turn one
distribution into the other. Tail loss is measured by CVaR, the mean loss in the worst 5% of cases
(or another level you choose).

It is a Python library and a command-line tool, with the numerical work in C++.

## Install

You need Python 3.11 or later and a C++20 compiler. From a copy of this repository:

```sh
pip install .
```

## Five-minute example

`examples/prices.csv` holds simulated prices of five made-up stocks, and `examples/weights.csv` a
portfolio. Run these commands from the repository folder.

**1. Turn prices into clean returns.** This also writes a data-quality report.

```bash
otstress prepare examples/prices.csv --layout wide --out returns.csv
```

```text
500 returns x 5 tickers, 2025-01-02 to 2026-12-02
Possible corporate actions to check: 6
```

**2. Find the worst case at a radius.**

```bash
otstress worst returns.csv --weights examples/weights.csv --radius 0.005
```

```text
CVaR                       1.9383%       2.9990%
Volatility                 0.9447%       1.1819%
```

**3. Ask how far the data is from a 5% CVaR limit.**

```bash
otstress breach returns.csv --weights examples/weights.csv --limit 0.05
```

```text
Breach radius: 0.0144329
On the tail days (the worst 5% of probability), 5 of 5 assets move. Largest average extra moves: ALPHA -4.08 percentage points, BRAVO -3.4 percentage points, CEDAR -2.72 percentage points.
```

So the limit breaks if, on the worst days, ALPHA falls about 4 points more than it did, BRAVO 3.4
more, and so on. That sentence is usually easier to judge than the radius itself.

**4. Write a report.** Open `report.html` in a browser. It is one file and works offline.

```bash
otstress report returns.csv --weights examples/weights.csv --limit 0.05 --out report.html
```

## Your own data

Prices can be in a long file (symbol, date, close), a wide file (one column per ticker), a wide file
of returns, or a single series. For a long file with other column names and US dates:

```sh
otstress prepare prices.csv --layout long --symbol-col ticker --date-col day \
  --value-col last --date-format %m/%d/%Y --thousands , --out returns.csv
```

Weights are a CSV with the columns `symbol` and `weight`. Negative weights are short positions.
`--equal-weights` needs no file.

## Commands

| Command | Result |
|---|---|
| `prepare` | Clean returns and a data-quality report |
| `calibrate` | A suggested radius, based on resampling |
| `worst` | Worst-case CVaR and volatility at a radius |
| `breach` | Smallest radius that reaches a CVaR limit |
| `scenarios` | The shifted scenarios as a CSV, and each stock's share of the loss |
| `compare` | Several portfolios side by side across radii |
| `report` | An HTML report with charts |

Each takes `--help`, and `--json` for exact numbers.

## From Python

```python
from otstress import StressTest, prepare

returns = prepare("examples/prices.csv", "wide").returns
test = StressTest(returns, [0.30, 0.25, 0.20, 0.15, 0.10], beta=0.05, p=2)

test.cvar  # 0.01938...
breach = test.breach(0.05)  # breach.epsilon is 0.01443...
worst = test.worst(breach.epsilon)
worst.scenarios  # the shifted distribution, as a table
worst.contributions  # adds up to worst.cvar
print(test.explain(worst))
```

## Limitations

- It covers linear portfolios and one-period returns with fixed weights. There are no options.
- It measures sensitivity to changes in the distribution. It does not forecast losses or give their
  probability.
- The result depends on the order `p`, the scales, the bounds on returns and the radius.
- The suggested radius is approximate and tends to be too small. In simulations at a nominal 90%
  level, the bound behind it covered the true CVaR 70% to 89% of the time. It is not valid for
  weights chosen on the same data.
- Possible corporate actions are flagged, never adjusted. Unadjusted ones can look like losses.
- The worst-case distribution is not always unique, especially for `p = 1`.
- Results are not investment advice or a regulatory capital figure.

## Documentation

- [User guide](docs/guide.md)
- [Maths note](docs/maths.md): formulas, proofs and sources
- [C++ walkthrough](docs/cpp-walkthrough.md)
- [NEPSE example](docs/nepse-example.md): the Nepal stock index, 2019 to 2026
- [Benchmarks](docs/benchmarks.md)

## Related tools

- [`skwdro`](https://pypi.org/project/skwdro/), [`dro`](https://pypi.org/project/dro/) and
  [`skfolio`](https://pypi.org/project/skfolio/) cover robust training and portfolio optimisation.
  `dro` can also return worst-case distributions for its own models.
- [SWIM](https://cran.r-project.org/package=SWIM) is an R package for stress testing by reweighting
  scenarios.

## Development

```sh
pip install ".[test,dev]"
pytest              # add -m slow for the coverage study
ruff check .
```

MIT licence.
