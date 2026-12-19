"""Order aggregation and price formation."""
from collections import Counter
from dataclasses import dataclass, field
from random import Random

from .agents import FundamentalTrader, MomentumTrader, Trader
from .config import MarketConfig, TraderParams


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
