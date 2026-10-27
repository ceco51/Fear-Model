# Agent-Based Market Model: ABC-SMC Parameter Estimation

This repository contains two scripts that calibrate an agent-based financial market model to observed market data using **Approximate Bayesian Computation with Sequential Monte Carlo (ABC-SMC)** via [`pyABC`](https://pyabc.readthedocs.io/).

The calibration target is the asset price path around the **COVID-19 crash (Feb-May 2020)** for Microsoft. The two scripts differ in one respect: whether fundamental traders are affected by a **fear** component after the COVID shock.

| Script | Model | Purpose |
|---|---|---|
| `estimate_financial.py` | Baseline (no fear) | Benchmark model: fundamental + momentum + algorithmic traders |
| `estimate_financial_fear.py` | Fear model | Baseline plus a fear term that influences fundamental traders after the COVID shock |

---

## Table of Contents

- [Model Overview](#model-overview)
- [Agents](#agents)
- [Market Mechanism](#market-mechanism)
- [Summary Statistics](#summary-statistics)
- [ABC-SMC Setup](#abc-smc-setup)
- [Differences Between the Two Scripts](#differences-between-the-two-scripts)
- [Requirements](#requirements)
- [Input Data](#input-data)
- [Usage](#usage)
- [Output](#output)
- [Known Caveats](#known-caveats)

---

## Model Overview

A market of **100 traders** (default) trades a single asset once per simulated day:

- 20 fundamental traders
- 20 momentum traders (long-term trend followers)
- 60 algorithmic traders (very short-term trend followers)

Each day, every trader independently decides whether to place a buy order, a sell order, or nothing. Buy and sell orders are matched, and the **unmatched** excess demand moves the price linearly (a simple market-maker / price-impact rule).

Because the simulator is stochastic and has no tractable likelihood, parameters are inferred by ABC: simulate the model with candidate parameters, compute summary statistics of the simulated returns, and accept candidates whose statistics are close to those observed in real data.

## Agents

All agents inherit from `Trader`. A trader places an order with probability

```
P(trade) = |signal| / num_traders_of_that_type
```

where `signal` is agent-specific (see below).

### `FundamentalTrader`

Trades on the gap between the intrinsic (fundamental) value and the market price.

```
mispricing = value - price                      # baseline model
mispricing = value - price - fear(day)          # fear model

signal = kappa1 * |mispricing| + kappa2 * |mispricing|^3
```

- Buys if `mispricing > 0`, sells otherwise.
- `kappa1` controls the linear response; `kappa2` the cubic (nonlinear) response to large mispricings.

**Fear (fear model only).** Fear is zero before the COVID shock and then decays exponentially:

```
fear(day) = 0                              if day < 58
fear(day) = f_max * exp(-theta * (day-58)) if day >= 58
```

Day 58 corresponds to the COVID shock (20 Feb 2020). Positive fear lowers perceived mispricing, pushing fundamental traders towards selling even when the price is below intrinsic value.

### `MomentumTrader`

Trades on an exponentially smoothed price change.

```
trend  = (1 - gamma) * trend + gamma * (price - previous_price)
signal = beta * tanh(trend)
```

- Buys if `trend > 0`, sells otherwise.
- `gamma` is the smoothing weight (higher means shorter memory); `beta` is the trading intensity.

The same class is used for two groups with different memory:

| Group | `gamma` | `beta` parameter |
|---|---|---|---|
| Long-term momentum (`momentum`) | 0.10 | `beta_lt` |
| Algorithmic traders (`algo`) | 0.99 | `beta_at` |

`gamma` values are hardcoded in `Market.__init__`, not estimated.

## Market Mechanism

The `Exchange` class holds the price and its history. Each day:

1. Read current intrinsic value, current price and previous price.
2. Collect orders from each trader group.
3. `matched = min(total_buy, total_sell)`.
4. Record the price, then update:

```
price <- max(price + alpha * (unmatched_buy - unmatched_sell), 0)
```

`alpha` is the price-impact coefficient (price change per unit of net unmatched demand). The price is floored at zero.

## Summary Statistics

`simulate_market` returns the following statistics, computed from simple daily returns of the simulated price path:

| Key | Description |
|---|---|
| `volatility` | Annualised standard deviation of returns (`std(ddof=1) * sqrt(252)`) |
| `min_returns` | Worst single-day return |
| `hill` | Hill tail-index estimator on `|returns|` (default `k=6`) |
| `kurtosis` | Excess kurtosis (Fisher, bias-corrected) |
| `autocorr_5` | Return autocorrelation at lag 5 |
| `autocorr_10` | Return autocorrelation at lag 10 |
| `min_price` | Lowest simulated price (matches the COVID trough) |

Observed targets for Microsoft used in both scripts (full COVID window):

```python
observed_stats = {
    "volatility": 0.5625,
    "min_returns": -0.1474,
    "hill": 2.7252,
    "kurtosis": 4.7682,
    "autocorr_5": 0.1479,
    "autocorr_10": -0.1733,
    "min_price": 129.62,
}
```

## ABC-SMC Setup

| Setting | Value |
|---|---|
| Algorithm | `pyabc.ABCSMC` |
| Distance | `pyabc.AdaptiveAggregatedDistance` over one absolute-difference function per statistic (weights adapt across generations) |
| Max generations | 35 (`max_populations`) |
| Minimum epsilon | 0.02 |
| Sampler | `MulticoreEvalParallelSampler(n_procs=12)` |
| Storage | SQLite database |

## Differences Between the Two Scripts

| Aspect | `estimate_financial.py` | `estimate_financial_fear.py` |
|---|---|---|
| Fear mechanism | None | Exponential decay from day 58 |
| Estimated parameters | 5 | 7 (adds `f_max`, `theta`) |
| `FundamentalTrader.make_order` | `(value, price)` | `(value, price, day)` |

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `scipy`, `matplotlib` (imported but not used for plotting in these scripts)
- `pyabc`

```bash
pip install numpy pandas scipy matplotlib pyabc
```

## Input Data

Both scripts read a CSV of daily intrinsic values:

- File: `fundamental_bias.csv`
- Format: a header row, then one value per row in the **first column**
- Must contain at least as many rows as simulated days (110 or 111)

The simulation starts at `initial_price = 144.64929199`.

## Usage

1. Edit the hardcoded paths (see [Known Caveats](#known-caveats)):
   - `file_path` in the `__main__` block (the CSV)
   - `db_path` in `setup_abc_pipeline` (the SQLite output)
2. Run the desired script:

```bash
python estimate_financial.py        # baseline model
python estimate_financial_fear.py   # fear model
```

Each script loads the intrinsic values, builds the ABC-SMC pipeline, and runs it, returning a `pyabc.History` object.

## Output

Results are written to the SQLite database at `db_path`. To inspect them:

```python
import pyabc

history = pyabc.History("sqlite:////path/to/your.db")
df, w = history.get_distribution(m=0, t=history.max_t)

# Posterior means
print((df.mul(w, axis=0)).sum())

# Plot posterior marginals
import matplotlib.pyplot as plt
pyabc.visualization.plot_kde_matrix(df, w)
plt.show()
```

## Known Caveats

- **Hardcoded paths.** Both scripts use absolute WSL/Windows paths (`/mnt/c/Users/...`). Change these or move them to command-line arguments or a config file before sharing.
- **Hill estimator.** Requires more than `k = 6` returns and is sensitive to `k`. It will fail if the sample is shorter than 7 returns.
- **Trade probability not clipped.** `|signal| / num_traders` can exceed 1; behaviour is then equivalent to trading with certainty.
