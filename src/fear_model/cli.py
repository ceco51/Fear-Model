"""Command-line entry points for simulations and ABC-SMC experiments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import MarketConfig, TraderParams, load_config
from .simulator import simulate_market
from .summary_statistics import summarize_prices


def read_series(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        next(reader, None)
        return np.asarray([float(row[0]) for row in reader if row], dtype=float)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML experiment configuration")
    parser.add_argument("--intrinsic", required=True, help="CSV with intrinsic values in first column")
    commands = parser.add_subparsers(dest="command", required=True)

    simulate = commands.add_parser("simulate", help="Simulate a single seeded price path")
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--output", default="outputs/simulated_prices.csv")

    calibrate = commands.add_parser("calibrate", help="Run pyABC calibration")
    calibrate.add_argument("--observed", help="CSV of observed asset prices; otherwise use YAML targets")
    calibrate.add_argument("--database", default="outputs/abc.db")
    args = parser.parse_args(argv)
    settings = load_config(args.config)
    market = MarketConfig(**settings.get("market", {}))
    values = read_series(args.intrinsic)

    if args.command == "simulate":
        params = TraderParams.from_mapping(settings["parameters"])
        prices = simulate_market(params, values, market, seed=args.seed)
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(dest, prices, delimiter=",", header="price", comments="")
        print(f"Saved {len(prices)} prices to {dest}")
    else:
        from .inference import run_abc

        observed = summarize_prices(read_series(args.observed)) if args.observed else settings["observed"]
        history = run_abc(values, market, observed, args.database,
                          supports=settings.get("priors"), **settings.get("abc", {}))
        print(json.dumps({"database": str(Path(args.database).resolve()),
                          "run_id": history.id, "last_population": history.max_t}))


if __name__ == "__main__":
    main()
