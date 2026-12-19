"""Empirical and simulated price paths use the same summary-statistic function."""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis


class InvalidPricePath(ValueError):
    """The seven calibration statistics are not finite for this path."""


STAT_KEYS = ("volatility", "min_returns", "hill", "kurtosis",
             "autocorr_5", "autocorr_10", "min_price")


def hill_estimator(returns, k: int = 6) -> float:
    x = np.sort(np.abs(np.asarray(returns, dtype=float)))[::-1]
    if k < 1 or len(x) <= k or x[k] <= 0:
        raise InvalidPricePath("Hill estimator needs k+1 positive absolute returns.")
    # Retain the original numerical offset for valid paths.
    denominator = np.mean(np.log(x[:k] / (x[k] + 1e-10)))
    if not np.isfinite(denominator) or denominator <= 0:
        raise InvalidPricePath("Hill tail estimate is undefined.")
    return float(1 / denominator)


def summarize_prices(prices, *, hill_k: int = 6) -> dict[str, float]:
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1 or len(prices) < max(14, hill_k + 2):
        raise InvalidPricePath("Price history is too short for the selected statistics.")
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise InvalidPricePath("Summary statistics require finite, strictly positive prices.")
    returns = np.diff(prices) / prices[:-1]
    if not np.isfinite(returns).all() or np.std(returns) == 0:
        raise InvalidPricePath("Returns are constant or non-finite.")
    series = pd.Series(returns)
    result = {
        "volatility": float(np.std(returns, ddof=1) * np.sqrt(252)),
        "min_returns": float(np.min(returns)),
        "hill": hill_estimator(returns, hill_k),
        "kurtosis": float(kurtosis(returns, fisher=True, bias=False)),
        "autocorr_5": float(series.autocorr(5)),
        "autocorr_10": float(series.autocorr(10)),
        "min_price": float(np.min(prices)),
    }
    if not all(np.isfinite(v) for v in result.values()):
        raise InvalidPricePath("At least one summary statistic is non-finite.")
    return result
