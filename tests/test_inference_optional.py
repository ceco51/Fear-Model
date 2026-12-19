"""A small pyABC/SQLite integration smoke test (requires the inference extra)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fear_model.config import MarketConfig, TraderParams, load_config
from fear_model.inference import run_abc
from fear_model.simulator import simulate_market
from fear_model.summary_statistics import summarize_prices

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("pyabc"), "pyABC not installed")
class TestABCIntegration(unittest.TestCase):
    def test_one_population(self):
        cfg = load_config(ROOT / "configs/baseline.yaml")
        market = MarketConfig(**cfg["market"])
        params = TraderParams.from_mapping(cfg["parameters"])
        values = np.loadtxt(ROOT / "data/example_intrinsic.csv", delimiter=",", skiprows=1)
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
