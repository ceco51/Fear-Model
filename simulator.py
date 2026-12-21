"""Market settings, order aggregation, price formation and stochastic simulation."""
from collections import Counter
from dataclasses import dataclass, field
from math import isfinite
from random import Random
from typing import Sequence

import numpy as np

from agents import FundamentalTrader, MomentumTrader, Trader, TraderParams


@dataclass(frozen=True)
class MarketConfig:
    initial_price: float = 144.64929199
    days: int = 111
    num_fundamental: int = 20
    num_momentum: int = 20
    num_algo: int = 60
    shock_day: int = 58
    gamma_lt: float = 0.20
    gamma_at: float = 0.99
    initial_trend: float = 130.0

    def __post_init__(self):
        if not isfinite(self.initial_price) or self.initial_price <= 0:
            raise ValueError("initial_price must be finite and positive.")
        if self.days < 2 or self.shock_day < 0:
            raise ValueError("days must be at least 2 and shock_day nonnegative.")
        if any(n < 0 for n in (self.num_fundamental, self.num_momentum, self.num_algo)):
            raise ValueError("Trader counts must be nonnegative.")
        if self.num_fundamental + self.num_momentum + self.num_algo == 0:
            raise ValueError("At least one trader is required.")
        if not all(0 <= g <= 1 for g in (self.gamma_lt, self.gamma_at)):
            raise ValueError("Smoothing parameters must be within [0, 1].")
        if not isfinite(self.initial_trend):
            raise ValueError("initial_trend must be finite.")


@dataclass
class Exchange:
    price: float
    alpha: float
    previous_price: float = field(init=False)
    price_history: list[float] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.previous_price = self.price

    def record_price(self) -> None:
        self.previous_price = self.price
        self.price_history.append(self.price)

    def adjust_price(self, unmatched_buy: int, unmatched_sell: int) -> None:
        self.price = max(self.price + self.alpha * (unmatched_buy - unmatched_sell), 0.0)


class Market:
    def __init__(self, params: TraderParams, config: MarketConfig, rng: Random):
        self.traders: dict[str, list[Trader]] = {
            "fundamental": [
                FundamentalTrader(config.num_fundamental, rng, params.kappa1,
                                  params.kappa2, params.theta, params.f_max,
                                  config.shock_day)
                for _ in range(config.num_fundamental)
            ],
            "momentum": [
                MomentumTrader(config.num_momentum, rng, config.gamma_lt,
                               params.beta_lt, config.initial_trend)
                for _ in range(config.num_momentum)
            ],
            "algo": [
                MomentumTrader(config.num_algo, rng, config.gamma_at,
                               params.beta_at, config.initial_trend)
                for _ in range(config.num_algo)
            ],
        }

    def collect_orders(self, trader_type: str, *args) -> tuple[int, int]:
        if trader_type not in self.traders:
            raise ValueError(f"Unknown trader type: {trader_type}")
        counts = Counter(trader.make_order(*args) for trader in self.traders[trader_type])
        return counts["buy"], counts["sell"]


def simulate_market(params: TraderParams, intrinsic_values: Sequence[float],
                    config: MarketConfig = MarketConfig(), *,
                    seed: int | None = None) -> np.ndarray:
    values = np.asarray(intrinsic_values, dtype=float)
    if values.ndim != 1 or len(values) < config.days:
        raise ValueError(f"Expected at least {config.days} intrinsic values.")
    if not np.isfinite(values[:config.days]).all():
        raise ValueError("Intrinsic values must be finite.")

    market = Market(params, config, Random(seed))
    exchange = Exchange(config.initial_price, params.alpha)
    for day, value in enumerate(values[:config.days]):
        price, previous = exchange.price, exchange.previous_price
        fb, fs = market.collect_orders("fundamental", value, price, day)
        mb, ms = market.collect_orders("momentum", previous, price)
        ab, ass = market.collect_orders("algo", previous, price)
        buy, sell = fb + mb + ab, fs + ms + ass
        matched = min(buy, sell)
        # Preserve the original timing: record pre-adjustment prices.
        exchange.record_price()
        exchange.adjust_price(buy - matched, sell - matched)

    return np.asarray(exchange.price_history, dtype=float)
