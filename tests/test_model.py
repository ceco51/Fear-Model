import csv
import math
import unittest
from pathlib import Path
from random import Random

import numpy as np

from fear_model.agents import FundamentalTrader, MomentumTrader
from fear_model.config import MarketConfig, TraderParams, load_config
from fear_model.market import Exchange, Market
from fear_model.simulator import simulate_market
from fear_model.summary_statistics import InvalidPricePath, STAT_KEYS, summarize_prices
from fear_model.inference import ABCSimulator, OBSERVED_MSFT, absolute_distance

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = load_config(ROOT / "configs/baseline.yaml")
PARAMS = TraderParams.from_mapping(SETTINGS["parameters"])
CONFIG = MarketConfig(**SETTINGS["market"])
VALUES = np.loadtxt(ROOT / "data/example_intrinsic.csv", delimiter=",", skiprows=1)


class TestAgents(unittest.TestCase):
    def test_fear_onset_and_decay(self):
        agent = FundamentalTrader(20, Random(5), 1, 0, 0.1, 10, 58)
        self.assertEqual(agent.calculate_fear(57), 0)
        self.assertEqual(agent.calculate_fear(58), 10)
        self.assertAlmostEqual(agent.calculate_fear(59), 10 * math.exp(-0.1))

    def test_buy_sell_and_no_trade(self):
        agent = FundamentalTrader(1, Random(5), 1, 0, 0.1, 0, 58)
        self.assertEqual(agent.make_order(20, 10, 0), "buy")
        self.assertEqual(agent.make_order(10, 20, 0), "sell")
        self.assertIsNone(agent.make_order(10, 10, 0))

    def test_momentum_update(self):
        agent = MomentumTrader(1, Random(5), 0.2, 0, 10)
        self.assertIsNone(agent.make_order(100, 105))
        self.assertAlmostEqual(agent.trend_signal, 9.0)


class TestMarket(unittest.TestCase):
    def test_price_impact_and_floor(self):
        exchange = Exchange(100, 0.5)
        exchange.record_price()
        exchange.adjust_price(8, 2)
        self.assertEqual(exchange.price, 103)
        self.assertEqual(exchange.price_history, [100])
        exchange.adjust_price(0, 1000)
        self.assertEqual(exchange.price, 0)

    def test_unknown_type(self):
        market = Market(PARAMS, CONFIG, Random(5))
        with self.assertRaises(ValueError):
            market.collect_orders("unknown")


class TestSimulator(unittest.TestCase):
    def test_seeded_replay(self):
        path = simulate_market(PARAMS, VALUES, CONFIG, seed=42)
        self.assertEqual(path.shape, (111,))
        self.assertEqual(path[0], CONFIG.initial_price)
        np.testing.assert_array_equal(path, simulate_market(PARAMS, VALUES, CONFIG, seed=42))
        self.assertFalse(np.array_equal(path, simulate_market(PARAMS, VALUES, CONFIG, seed=43)))

    def test_zero_response(self):
        p = TraderParams(0, 0, 0, 0, 0.1, 10, 1)
        path = simulate_market(p, VALUES, CONFIG, seed=42)
        np.testing.assert_array_equal(path, np.full(CONFIG.days, CONFIG.initial_price))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate_market(PARAMS, [100], CONFIG)
        with self.assertRaises(ValueError):
            simulate_market(PARAMS, np.full(111, np.nan), CONFIG)
        with self.assertRaises(ValueError):
            MarketConfig(initial_price=0)

    def test_original_algorithm_reference(self):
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
        np.testing.assert_array_equal(expected, simulate_market(PARAMS, VALUES, CONFIG, seed=23))


class TestStatistics(unittest.TestCase):
    def test_valid_summary(self):
        result = summarize_prices(simulate_market(PARAMS, VALUES, CONFIG, seed=42))
        self.assertEqual(tuple(result), STAT_KEYS)
        self.assertTrue(all(np.isfinite(v) for v in result.values()))

    def test_invalid_path(self):
        for path in ([10] * 111, [0] * 111, [1, 2]):
            with self.subTest(path=path[:3]), self.assertRaises(InvalidPricePath):
                summarize_prices(path)

    def test_abc_adapter_invalid_path(self):
        p = TraderParams(0, 0, 0, 0, 0.1, 10, 1)
        stats = ABCSimulator(VALUES, CONFIG)(vars(p))
        self.assertEqual(stats, {key: 1e12 for key in STAT_KEYS})

    def test_distance(self):
        self.assertEqual(absolute_distance({"hill": 2}, {"hill": 4}, key="hill"), 2)
        self.assertEqual(set(OBSERVED_MSFT), set(STAT_KEYS))


if __name__ == "__main__":
    unittest.main()
