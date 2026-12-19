"""Pure simulation interface: returns prices, not estimation summaries."""
from random import Random
from typing import Sequence

import numpy as np

from .config import MarketConfig, TraderParams
from .market import Exchange, Market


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
