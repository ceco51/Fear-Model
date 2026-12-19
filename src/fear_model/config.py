"""Model and experiment settings, independent of the inference algorithm."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Mapping

import yaml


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


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return data
