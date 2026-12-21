"""Optional pyABC adapter. The simulator does not depend on pyABC."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Mapping

import numpy as np

from agents import TraderParams
from simulator import MarketConfig, simulate_market
from summary_statistics import InvalidPricePath, STAT_KEYS, summarize_prices


DEFAULT_PRIORS = {
    "kappa1": (0.00001, 2.0),
    "kappa2": (0.00001, 1.0),
    "beta_lt": (0.00001, 5.0),
    "beta_at": (0.00001, 5.0),
    "f_max": (5.0, 23.0),
    "theta": (0.025, 0.2),
    "alpha": (0.1, 4.0),
}


def make_prior(supports=None):
    import pyabc

    supports = DEFAULT_PRIORS if supports is None else supports
    if set(supports) != set(DEFAULT_PRIORS):
        raise ValueError("Prior specification must include all seven model parameters.")
    if any(len(v) != 2 or v[0] < 0 or v[1] <= 0 for v in supports.values()):
        raise ValueError("Uniform priors need nonnegative location and positive scale.")
    return pyabc.Distribution(
        **{name: pyabc.RV("uniform", *bounds) for name, bounds in supports.items()}
    )


OBSERVED_MSFT = {
    "volatility": 0.5625307896110896,
    "min_returns": -0.14739037026916466,
    "hill": 2.725239195945611,
    "kurtosis": 4.768185731800081,
    "autocorr_5": 0.14789286268049906,
    "autocorr_10": -0.1733290726327734,
    "min_price": 129.62115478515625,
}


@dataclass
class ABCSimulator:
    intrinsic_values: np.ndarray
    config: MarketConfig

    def __call__(self, parameters):
        prices = simulate_market(TraderParams.from_mapping(parameters),
                                 self.intrinsic_values, self.config)
        try:
            return summarize_prices(prices)
        except InvalidPricePath:
            # Explicit finite penalty allows adaptive distance initialization
            # while making invalid trajectories very poor matches.
            return {key: 1e12 for key in STAT_KEYS}


def absolute_distance(x, y, *, key):
    return abs(x[key] - y[key])


def run_abc(intrinsic_values, config: MarketConfig,
            observed: Mapping[str, float], database: str | Path, *,
            supports=None, workers: int = 12, population_size: int = 100,
            max_populations: int = 35, minimum_epsilon: float = 0.02):
    import pyabc

    if set(observed) != set(STAT_KEYS) or not all(np.isfinite(v) for v in observed.values()):
        raise ValueError("Observed targets must contain seven finite summary statistics.")
    if workers < 1 or population_size < 1 or max_populations < 1 or minimum_epsilon < 0:
        raise ValueError("Invalid ABC run settings.")
    values = np.asarray(intrinsic_values, dtype=float)
    if values.ndim != 1 or len(values) < config.days or not np.isfinite(values[:config.days]).all():
        raise ValueError("Intrinsic values must be finite and cover the simulation horizon.")
    destination = Path(database).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    distances = [partial(absolute_distance, key=key) for key in STAT_KEYS]
    sampler = (pyabc.sampler.SingleCoreSampler() if workers == 1
               else pyabc.sampler.MulticoreEvalParallelSampler(n_procs=workers))
    abc = pyabc.ABCSMC(
        models=ABCSimulator(values, config),
        parameter_priors=make_prior(supports),
        distance_function=pyabc.AdaptiveAggregatedDistance(distances),
        population_size=population_size,
        sampler=sampler,
    )
    abc.new("sqlite:///" + destination.as_posix(), dict(observed))
    return abc.run(max_nr_populations=max_populations, minimum_epsilon=minimum_epsilon)
