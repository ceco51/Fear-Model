"""Two regression/smoke tests for the simulation and calibration workflows."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from random import Random

import numpy as np

from inference import run_abc
from run_experiment import EXAMPLE_PARAMS, read_series
from simulator import MarketConfig, simulate_market
from summary_statistics import STAT_KEYS, summarize_prices


ROOT = Path(__file__).resolve().parents[1]
CONFIG = MarketConfig()
PARAMS = EXAMPLE_PARAMS
VALUES = read_series(ROOT / "data/example_intrinsic.csv")


class TestSimulator(unittest.TestCase):
    def test_seeded_simulation_matches_reference(self):
        # Independent procedural rendition of original trading and price timing.
        rng = Random(23)
        price = previous = CONFIG.initial_price
        trends = [[CONFIG.initial_trend] * CONFIG.num_momentum,
                  [CONFIG.initial_trend] * CONFIG.num_algo]
        expected = []
        for day, fundamental in enumerate(VALUES[:CONFIG.days]):
            fear = 0 if day < CONFIG.shock_day else PARAMS.f_max * np.exp(
                -PARAMS.theta * (day - CONFIG.shock_day))
            mispricing = fundamental - price - fear
            signal = PARAMS.kappa1 * abs(mispricing) + PARAMS.kappa2 * abs(mispricing)**3
            net = 0
            for _ in range(CONFIG.num_fundamental):
                if rng.random() < abs(signal) / CONFIG.num_fundamental:
                    net += 1 if mispricing > 0 else -1
            for index, (gamma, beta) in enumerate(((CONFIG.gamma_lt, PARAMS.beta_lt),
                                                    (CONFIG.gamma_at, PARAMS.beta_at))):
                for i, trend in enumerate(trends[index]):
                    trend = (1 - gamma) * trend + gamma * (price - previous)
                    trends[index][i] = trend
                    if rng.random() < abs(beta * np.tanh(trend)) / len(trends[index]):
                        net += 1 if trend > 0 else -1
            expected.append(price)
            previous = price
            price = max(price + PARAMS.alpha * net, 0)
        actual = simulate_market(PARAMS, VALUES, CONFIG, seed=23)
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(actual, simulate_market(PARAMS, VALUES, CONFIG, seed=23))
        stats = summarize_prices(actual)
        self.assertEqual(tuple(stats), STAT_KEYS)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))


@unittest.skipUnless(importlib.util.find_spec("pyabc"), "pyABC not installed")
class TestABCIntegration(unittest.TestCase):
    def test_one_population(self):
        market, params, values = CONFIG, PARAMS, VALUES
        observed = summarize_prices(simulate_market(params, values, market, seed=42))
        supports = {name: (value * .9, value * .2) for name, value in vars(params).items()}
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "smoke.db"
            history = run_abc(values, market, observed, db, supports=supports,
                              workers=1, population_size=8, max_populations=1,
                              minimum_epsilon=0)
            self.assertTrue(db.exists())
            self.assertEqual(history.max_t, 0)
            posterior, weights = history.get_distribution(m=0, t=0)
            self.assertEqual(len(posterior), 8)
            self.assertAlmostEqual(float(np.sum(weights)), 1.0)


if __name__ == "__main__":
    unittest.main()
