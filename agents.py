"""Individual trader decision rules."""
from dataclasses import dataclass
from math import exp, isfinite, tanh
from random import Random
from typing import Mapping


@dataclass(frozen=True)
class TraderParams:
    kappa1: float
    kappa2: float
    beta_lt: float
    beta_at: float
    theta: float
    f_max: float
    alpha: float

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Trader parameters must be finite and nonnegative.")

    @classmethod
    def from_mapping(cls, parameters: Mapping[str, float]):
        return cls(**parameters)


@dataclass
class Trader:
    num_traders: int
    rng: Random

    def should_trade(self, signal: float) -> bool:
        # Saturation at 1 is equivalent to the original random < raw probability.
        probability = min(1.0, abs(signal) / self.num_traders)
        return self.rng.random() < probability

    def make_order(self, *args) -> str | None:
        raise NotImplementedError


@dataclass
class FundamentalTrader(Trader):
    kappa1: float
    kappa2: float
    theta: float
    f_max: float
    shock_day: int

    def calculate_fear(self, day: int) -> float:
        if day < self.shock_day:
            return 0.0
        return self.f_max * exp(-self.theta * (day - self.shock_day))

    def make_order(self, current_value: float, current_price: float,
                   day: int) -> str | None:
        mispricing = current_value - current_price - self.calculate_fear(day)
        signal = self.kappa1 * abs(mispricing) + self.kappa2 * abs(mispricing)**3
        if self.should_trade(signal):
            return "buy" if mispricing > 0 else "sell"
        return None


@dataclass
class MomentumTrader(Trader):
    gamma: float
    beta: float
    trend_signal: float

    def make_order(self, previous_price: float, current_price: float) -> str | None:
        self.trend_signal = ((1 - self.gamma) * self.trend_signal
                             + self.gamma * (current_price - previous_price))
        if self.should_trade(self.beta * tanh(self.trend_signal)):
            return "buy" if self.trend_signal > 0 else "sell"
        return None
