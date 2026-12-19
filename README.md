# Fear and Financial Contagion in Asset Markets

A stochastic agent-based financial market simulator and likelihood-free Bayesian calibration workflow, based on the public Fear-Model research code by Francesco Renzini.

The model studies how fear following a shock changes the decisions of fundamental traders, while interacting with momentum traders and short-memory algorithmic traders. The ABC-SMC workflow uses seven statistical features of the price and return paths.

## Quick start

Python 3.10 or later. A synthetic fundamental-value path is included for a reproducible smoke demonstration.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"
fear-model --config configs/baseline.yaml --intrinsic data/example_intrinsic.csv simulate --seed 42
python -m pytest -q
```

The example writes a 111-day price trajectory to `outputs/simulated_prices.csv`. The inputs and parameters for this example are illustrative, not empirical observations or estimates.

![Example simulated price trajectories from synthetic inputs](docs/example_paths.png)

## Model

The default market contains 20 fundamental, 20 momentum, and 60 algorithmic traders. Fundamental traders' signals depend on linear and cubic mispricing adjusted for exponentially decaying fear following the shock. Momentum agents respond to exponentially smoothed price changes; the long and short memory groups use different smoothing weights. Unmatched aggregate orders move the asset price linearly, subject to a zero floor.

The simulator records prices just before each daily price update, preserving the original model's timing. The default 111 recorded prices produce 110 simple daily returns.

## Calibrating to observed data

The original experiment uses Microsoft price data around the COVID-19 market shock. The seven original observed statistics and the initial price are reproduced in `configs/baseline.yaml`. The original intrinsic-value inputs (`fundamental_bias.csv`) were not part of the public repository and are not fabricated here. Supply these data to reproduce the empirical calibration. A CSV must start with a header and contain at least 111 numeric values in its first column.

```bash
python -m pip install -e ".[inference]"
fear-model --config configs/baseline.yaml --intrinsic data/fundamental_bias.csv calibrate --database outputs/msft.db
```

To instead compute targets from a CSV of observed prices, add `--observed data/observed_prices.csv` after `calibrate`. Ensure observed and simulated paths represent the same time window and price convention.

The ABC-SMC workflow uses adaptive aggregation of absolute differences for annualized volatility, minimum return, Hill tail index, excess kurtosis, two lagged autocorrelations and minimum price. The original seven uniform priors (location, scale), population size (100), maximum populations (35), minimum epsilon (0.02), and local worker count (12) are preserved by default. Change the worker count to match your machine. For a cluster, configure a suitable pyABC distributed sampler; the default multiprocessing sampler is local, not a multi-node implementation.

ABC replicates are stochastic; individual simulations can be replayed using a seed, but exact replay of a parallel ABC run is not currently guaranteed. The original distance aggregation is retained. Undefined summary statistics (for example after a price reaches zero) receive a large finite penalty in the adapter; this is a deliberate new safeguard, not equivalent to explicit rejection under all adaptive weight settings. Inspect invalid-path frequency and sensitivity to this choice before publishing new estimates.

Access saved results:

```python
import pyabc
history = pyabc.History("sqlite:///outputs/msft.db")
posterior, weights = history.get_distribution(m=0, t=history.max_t)
```

## Python interface

```python
import numpy as np
from fear_model import MarketConfig, TraderParams, simulate_market
from fear_model.summary_statistics import summarize_prices

values = np.loadtxt("data/example_intrinsic.csv", delimiter=",", skiprows=1)
params = TraderParams(kappa1=.25, kappa2=.002, beta_lt=1,
                      beta_at=1, theta=.08, f_max=14, alpha=.5)
prices = simulate_market(params, values, MarketConfig(), seed=42)
print(summarize_prices(prices))
```

## Architecture

| Module | Responsibility |
|---|---|
| `config` | Validated model settings and parameter structures |
| `agents` | Trader behavior and fear dynamics |
| `market` | Order aggregation and price formation |
| `simulator` | Stochastic model execution |
| `summary_statistics` | Shared statistics for observed and simulated prices |
| `priors` | Prior specification independent of model execution |
| `inference` | ABC-SMC integration and result storage |
| `cli` | Reproducible command-line experiment entry points |

The simulator can be used without pyABC, which is an optional dependency. Tests cover trader behavior, price formation, repeatability, validation, summary statistics and a procedural reference for the original simulation timing. GitHub Actions runs tests on Python 3.10 and 3.12. A package version is provided, but dependencies are bounded rather than fully locked. For a published replication, record the exact installed dependency versions and input data provenance.

## Attribution and scope

Refactored from [the public Fear-Model repository](https://github.com/ceco51/Fear-Model). The original economic mechanisms and defaults are retained; the original single-model calibration script does not implement the full Bayesian model comparison or posterior predictive analysis from the broader research project. No new empirical conclusions are claimed. No software license has been assigned by this refactor; the repository owner should select one before redistribution.

## Original replication script

The original [`estimate_financial_fear.py`](estimate_financial_fear.py) and [original documentation](docs/legacy_README.md) are preserved unchanged for historical replication. The new interface was checked against the original code using the example inputs: all seven summary statistics agreed to numerical precision for 50 seeds. This is a simulation equivalence check for the tested parameter set, not a validation of the empirical ABC posterior.
