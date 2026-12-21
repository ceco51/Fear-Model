"""Run a seeded simulation or calibrate the model using ABC-SMC."""
import argparse
from pathlib import Path

import numpy as np

from agents import TraderParams
from inference import OBSERVED_MSFT, run_abc
from simulator import MarketConfig, simulate_market
from summary_statistics import summarize_prices


# Illustrative parameters for the synthetic example (not fitted estimates).
EXAMPLE_PARAMS = TraderParams(
    kappa1=0.25, kappa2=0.002, beta_lt=1.0, beta_at=1.0,
    theta=0.08, f_max=14.0, alpha=0.5,
)


def read_series(path):
    """Read the first numeric column of a CSV with a header."""
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, ndmin=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intrinsic", required=True, help="CSV of intrinsic values")
    parser.add_argument("--calibrate", action="store_true", help="Run ABC-SMC instead of a single simulation")
    parser.add_argument("--observed", help="CSV of observed prices; otherwise use the original MSFT targets")
    parser.add_argument("--seed", type=int, default=42, help="Seed for a single simulation")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default="outputs/simulated_prices.csv")
    parser.add_argument("--database", default="outputs/abc.db")
    args = parser.parse_args()

    config = MarketConfig()
    values = read_series(args.intrinsic)

    if args.calibrate:
        observed = summarize_prices(read_series(args.observed)) if args.observed else OBSERVED_MSFT
        history = run_abc(values, config, observed, args.database, workers=args.workers)
        print(f"ABC run {history.id}: population {history.max_t}, database {args.database}")
    else:
        prices = simulate_market(EXAMPLE_PARAMS, values, config, seed=args.seed)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(output, prices, delimiter=",", header="price", comments="")
        print(f"Saved {len(prices)} prices to {output}")


if __name__ == "__main__":
    main()
