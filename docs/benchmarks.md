# Benchmarks

## Speed

Measured on an Intel Core i3-1115G4 laptop with Linux, GCC 16 and Python 3.14, one thread, simulated
returns, radius 0.01, equal weights and a floor of −100%. Times are medians. The C++ column includes
setting up the solver. The last column is a full `worst` call, which also builds the scenario table.

| Scenarios | Assets | p | NumPy reference | C++ | Ratio | `worst` in Python |
|---|---|---|---|---|---|---|
| 5 | 2 | 1 | 0.707 ms | 0.00543 ms | 130x | 0.791 ms |
| 5 | 2 | 2 | 0.745 ms | 0.00597 ms | 125x | 0.789 ms |
| 277 | 19 | 1 | 2.06 ms | 0.371 ms | 6x | 1.34 ms |
| 277 | 19 | 2 | 2.11 ms | 0.43 ms | 5x | 1.4 ms |
| 2,000 | 50 | 1 | 20.6 ms | 6.22 ms | 3x | 9.33 ms |
| 2,000 | 50 | 2 | 25.4 ms | 7.37 ms | 3x | 11.1 ms |

2,000 scenarios, 50 assets, p = 2:
breach search 7.21 ms, 50-radius sweep 349 ms, 2,000 bootstrap resamples 18.9 ms

The C++ solver is over 100 times faster on tiny problems, where NumPy's fixed cost per call dominates, but
only 3 to 6 times faster on larger ones, where NumPy spends its time in compiled loops as well. For one
solve, either is fast enough. In Python, building the table takes longer than solving, except on the
largest problem.

Run `python benchmarks/speed.py` to repeat this.

## Coverage

How often did the bound behind `calibrate` cover the true 95% CVaR, at a **nominal 90%**? Each row uses
10,000 simulations with 500 resamples, so each figure has a standard error of at most 0.5 points.

| Returns | n | Simple bootstrap | This method |
|---|---|---|---|
| Normal | 250 | 83.9% | 88.6% |
| Student t, 4 df | 250 | 77.1% | 85.1% |
| Student t, 4 df | 1,000 | 82.9% | 87.4% |
| GARCH(1,1) with t(5) shocks | 250 | 60.6% | 70.1% |

**Every figure is below 90%.** The bound is worst when volatile days cluster, as they do in real markets.

The simple method is the basic bootstrap bound, `2c − quantile`, with the same blocks. The GARCH model
is `h = 0.05 + 0.1x² + 0.85h`, with shocks scaled to variance 1, judged against its long-run CVaR.

Run `python benchmarks/coverage_study.py garch-250` to repeat a row.
