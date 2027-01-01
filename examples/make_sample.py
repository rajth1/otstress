"""Make the simulated prices used in the README. These are not real stocks.

python examples/make_sample.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# symbol: (sensitivity to the market, own daily volatility, weight)
STOCKS = {
    "ALPHA": (0.8, 0.008, 0.30),
    "BRAVO": (1.0, 0.010, 0.25),
    "CEDAR": (1.3, 0.014, 0.20),
    "DELTA": (0.6, 0.007, 0.15),
    "EMBER": (1.6, 0.020, 0.10),
}


def main():
    rng = np.random.default_rng(2027)
    days = pd.bdate_range("2025-01-01", periods=501, name="date")
    # Shocks from a t distribution with 5 degrees of freedom have fat tails.
    market = 0.008 * rng.standard_t(5, 500) * np.sqrt(3 / 5)
    prices = {}
    for symbol, (sensitivity, volatility, _) in STOCKS.items():
        own = volatility * rng.standard_t(5, 500) * np.sqrt(3 / 5)
        growth = np.concatenate([[1.0], 1 + 0.0002 + sensitivity * market + own])
        prices[symbol] = (100 * growth.cumprod()).round(2)
    pd.DataFrame(prices, index=days).to_csv(
        HERE / "prices.csv", date_format="%Y-%m-%d", lineterminator="\n"
    )
    with open(HERE / "weights.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("symbol,weight\n")
        f.writelines(f"{symbol},{weight}\n" for symbol, (_, _, weight) in STOCKS.items())


if __name__ == "__main__":
    main()
