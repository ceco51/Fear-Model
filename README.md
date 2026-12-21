# Fear and Financial Contagion in Asset Markets

A stochastic agent-based financial market simulator and Approximate Bayesian Computation–Sequential Monte Carlo (ABC-SMC) calibration workflow. The model investigates how fear following a shock affects fundamental trading and interacts with momentum trading.

## Model

The default market consists of 20 fundamental, 20 long-memory momentum, and 60 short-memory algorithmic traders. Fundamental traders' decisions depend on linear and cubic mispricing adjusted for exponentially decaying fear after the shock. Momentum traders respond to exponentially smoothed price changes. Excess buy or sell orders move the price linearly, subject to a zero floor.

The simulator records 111 pre-adjustment daily prices (110 returns). The calibration targets seven Microsoft price-path statistics for the COVID-19 market shock: annualized volatility, minimum return, Hill tail index, excess kurtosis, return autocorrelations at lags 5 and 10, and minimum price.

## Installation

Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

**1. Simulate a price path with synthetic inputs:**

```bash
python run_experiment.py --intrinsic data/example_intrinsic.csv --seed 42
```

The example writes prices to `outputs/simulated_prices.csv`. The inputs and parameters are illustrative, not empirical observations or estimates.

**2. Calibrate the model using ABC-SMC:**

```bash
python run_experiment.py --intrinsic data/fundamental_bias.csv --calibrate --workers 12 --database outputs/msft.db
```

The original intrinsic-value data are not included. Supply a CSV with a header and at least 111 numeric values in its first column. Default targets, priors, and ABC settings are in `inference.py`; experiment settings can be adjusted in the code. To calculate targets from your own observed-price CSV, add `--observed path/to/prices.csv`. Match the observation window and price convention.

The default calibration uses 100 particles, up to 35 populations, adaptive aggregation of absolute differences, and 12 local workers. Exact replay of parallel ABC runs is not guaranteed. Invalid paths receive a large finite penalty as in the previous refactored version; inspect the sensitivity of adaptive distance weighting to this choice before using it for new empirical conclusions.

## Repository structure

| File | Responsibility |
| --- | --- |
| `agents.py` | Trader behavior and parameters |
| `simulator.py` | Market configuration, price formation and simulation |
| `summary_statistics.py` | Common statistics for empirical and simulated prices |
| `inference.py` | Priors, distances and ABC-SMC calibration |
| `run_experiment.py` | Simulation and calibration entry point |
| `data/example_intrinsic.csv` | Synthetic demonstration input |
| `tests/test_workflow.py` | Seeded simulation regression and ABC-SMC integration smoke tests |

Run the tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs both tests on Python 3.10 and 3.12. The original replication script, [estimate_financial_fear.py](estimate_financial_fear.py), is preserved unchanged for historical reference; use the modular implementation for new experiments. The original script performs single-model calibration, not the full model comparison from the broader project.

## License

[MIT License](license.txt).
