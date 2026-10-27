import random
import numpy as np
import csv 
from collections import Counter
from dataclasses import dataclass
import pandas as pd
import pyabc
from scipy.stats import kurtosis
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict

@dataclass
class TraderParams:
    kappa1: float
    kappa2: float
    beta_lt: float
    beta_at: float
    alpha: float

class Exchange:
    def __init__(self, initial_price: float, alpha: float):
        self.price = initial_price
        self.alpha = alpha
        self.previous_price = initial_price
        self.price_history: List[float] = [] # An empty list at initialization 
    
    def record_price(self) -> None:
        """Record current price in history and update previous price."""
        self.previous_price = self.price
        self.price_history.append(self.price)

    def adjust_price(self, unmatched_buy: int, unmatched_sell: int) -> None:
        """Adjust price based on supply and demand."""
        net_demand = unmatched_buy - unmatched_sell
        self.price = max(self.price + self.alpha * net_demand, 0)

class Trader:
    def __init__(self, num_traders: int):
        self.num_traders = num_traders
    
    def should_trade(self, signal: float) -> bool:
        """Determine if trader should place an order based on probability."""
        return random.random() < (abs(signal) / self.num_traders)
    
    def make_order(self, *args) -> Optional[str]:
        raise NotImplementedError("Subclasses must implement make_order")

class FundamentalTrader(Trader):
    def __init__(self, kappa1: float, kappa2: float, num_traders: int):
        super().__init__(num_traders=num_traders)
        self.kappa1 = kappa1
        self.kappa2 = kappa2

    def make_order(self, current_value: float, current_price: float) -> Optional[str]:
        mispricing = current_value - current_price
        # Here fear for trading signal
        trading_signal = self.kappa1 * abs(mispricing) + self.kappa2 * abs(mispricing)**3
        
        if self.should_trade(trading_signal):
            return "buy" if mispricing > 0 else "sell"
        return None

class MomentumTrader(Trader):
    def __init__(self, gamma: float, beta: float, num_traders: int):
        super().__init__(num_traders=num_traders)
        self.gamma = gamma
        self.beta = beta
        #self.trend_signal = 0.0 # This might have to be adjusted
        self.trend_signal = 144.64929199

    def make_order(self, previous_price: float, current_price: float) -> Optional[str]:
        price_change = current_price - previous_price
        self.trend_signal = (1 - self.gamma) * self.trend_signal + self.gamma * price_change
        trading_signal = self.beta * np.tanh(self.trend_signal)#np.tanh(abs(self.trend_signal))

        if self.should_trade(trading_signal):
            return "buy" if self.trend_signal > 0 else "sell"
        return None

class Market:
    def __init__(self, params: TraderParams, num_fundamental: int, num_momentum: int, num_algo: int):
        """
        Initialize market with different types of traders.
        
        Args:
            params: Trading parameters for all trader types
            num_fundamental: Number of fundamental traders
            num_momentum: Number of long-term momentum traders
            num_algo: Number of algorithmic traders
        """
        self.traders = {
            'fundamental': [
                FundamentalTrader(params.kappa1, params.kappa2, num_fundamental)
                for _ in range(num_fundamental)
            ],
            'momentum': [
                #gamma was 0.01
                MomentumTrader(gamma=0.1, beta=params.beta_lt, num_traders=num_momentum)
                for _ in range(num_momentum)
            ],
            'algo': [
                MomentumTrader(gamma=0.99, beta=params.beta_at, num_traders=num_algo)
                for _ in range(num_algo)
            ]
        }
    
    def collect_orders(self, trader_type: str, *args) -> Tuple[int, int]:
        """
        Collect and count buy/sell orders from specified trader type.
        
        Args:
            trader_type: Type of traders to collect orders from ('fundamental', 'momentum', 'algo')
            *args: Arguments to pass to traders' make_order method
        
        Returns:
            Tuple of (buy_orders, sell_orders)
        """
        if trader_type not in self.traders:
            raise ValueError(f"Invalid trader type: {trader_type}")
            
        orders = [trader.make_order(*args) for trader in self.traders[trader_type]]
        order_counts = Counter(order for order in orders if order is not None)
        return order_counts.get("buy", 0), order_counts.get("sell", 0)

def hill_estimator(returns, k=6):
        x = np.abs(returns)
        sorted_x = np.sort(x)[::-1]
        log_ratio = np.log(sorted_x[:k] / (sorted_x[k] + 1e-10))  # Avoid zero division
        return 1 / np.mean(log_ratio)

def simulate_market(parameter: Dict, intrinsic_values: List[float], initial_price: float,
                   num_fundamental: int = 20, num_momentum: int = 20, num_algo: int = 60) -> Dict:
    """
    Simulation function compatible with pyABC's interface.
    Returns summary statistics directly.
    """
    params = TraderParams(
        kappa1=parameter['kappa1'],
        kappa2=parameter['kappa2'],
        beta_lt=parameter['beta_lt'],
        beta_at=parameter['beta_at'],
        alpha=parameter['alpha']
    )
    
    market = Market(
        params=params,
        num_fundamental=num_fundamental,
        num_momentum=num_momentum,
        num_algo=num_algo
    )
    
    exchange = Exchange(
        initial_price=initial_price,
        alpha=params.alpha
    )
    
    # Run simulation
    for day in range(110): #90 (i.e., untill the Covid bottom)
        current_value = intrinsic_values[day]
        current_price = exchange.price
        previous_price = exchange.previous_price
        
        fund_buy, fund_sell = market.collect_orders('fundamental', current_value, current_price)
        momentum_buy, momentum_sell = market.collect_orders('momentum', previous_price, current_price)
        algo_buy, algo_sell = market.collect_orders('algo', previous_price, current_price)
        
        total_buy = fund_buy + momentum_buy + algo_buy
        total_sell = fund_sell + momentum_sell + algo_sell
        matched_orders = min(total_buy, total_sell)
        
        exchange.record_price()
        exchange.adjust_price(
            total_buy - matched_orders,
            total_sell - matched_orders
        )
    
    # Calculate returns and summary statistics
    prices = np.array(exchange.price_history)
    returns = np.diff(prices) / prices[:-1]
    returns_series = pd.Series(returns)

    return {
        "volatility": float((np.std(returns, ddof = 1)) * np.sqrt(252)),
        "min_returns": float(np.min(returns)),
        "hill": float(hill_estimator(returns)),
        "kurtosis": float(kurtosis(returns, fisher=True, bias=False)),
        "autocorr_5": float(returns_series.autocorr(5)),
        "autocorr_10": float(returns_series.autocorr(10)),
        "min_price": float(np.min(prices))
    }


# Define individual distance functions for each summary statistic
def distance_volatility(x, y):
    return abs(x["volatility"] - y["volatility"])

def distance_min(x, y):
    return abs(x["min_returns"] - y["min_returns"])

def distance_hill(x, y):
    return abs(x["hill"] - y["hill"])

def distance_kurtosis(x, y):
    return abs(x["kurtosis"] - y["kurtosis"])

def distance_autocorr_5(x, y):
    return abs(x["autocorr_5"] - y["autocorr_5"])

def distance_autocorr_10(x, y):
    return abs(x["autocorr_10"] - y["autocorr_10"])

def distance_min_price(x, y):
    return abs(x["min_price"] - y["min_price"])

# Set up priors
prior = pyabc.Distribution(
    kappa1=pyabc.RV('uniform', 0.00001, 2),
    kappa2=pyabc.RV('uniform', 0.00001, 1),
    beta_lt=pyabc.RV('uniform', 0.00001, 2),
    beta_at=pyabc.RV('uniform', 0.00001, 5),
    alpha=pyabc.RV('uniform', 0.1, 5)
)

def setup_abc_pipeline(observed_summary_stats: Dict, intrinsic_values: List[float], 
                      initial_price: float) -> pyabc.ABCSMC:
    """
    Set up the ABC-SMC pipeline for parameter estimation using AggregatedDistance.
    """
    def simulation_wrapper(parameter):
        return simulate_market(
            parameter=parameter,
            intrinsic_values=intrinsic_values,
            initial_price=initial_price
        )
    
    # Create aggregated distance with individual distance functions
    distance = pyabc.AdaptiveAggregatedDistance([
        distance_volatility,
        distance_min,
        distance_hill,
        distance_kurtosis,
        distance_autocorr_5,
        distance_autocorr_10,
        distance_min_price
    ])
    
    db_path = "/mnt/c/Users/Francesco/Desktop/FearModel/market_model_no_fear_MARCH20.db"
    
    # Initialize ABCSMC
    abc = pyabc.ABCSMC(
        models=simulation_wrapper,
        parameter_priors=prior,
        distance_function=distance,
        population_size=50,
        sampler=pyabc.sampler.MulticoreEvalParallelSampler(n_procs=12)
    )
    
    # Initialize the ABC run with observed data
    abc.new("sqlite:///" + db_path, observed_summary_stats)
    
    return abc

def run_parameter_estimation(intrinsic_values: List[float], 
                           initial_price: float, max_populations: int = 35):
    #observed_stats = {
        #"volatility": 0.5867968039598377,
        #"min_returns": -0.14739037026916466,
        #"hill": 2.9721723501424475,
        #"autocorr_5": 0.10509021041692397,
        #"autocorr_10": -0.16201100659881748
    #} 90 days
    
    observed_stats = {
        "volatility": 0.5625307896110896,
        "min_returns": -0.14739037026916466,
        "hill": 2.725239195945611,
        "kurtosis": 4.768185731800081,
        "autocorr_5": 0.14789286268049906,
        "autocorr_10": -0.1733290726327734,
        "min_price": 129.62115478515625
    } #110 days
    
    # Setup and run ABC
    abc = setup_abc_pipeline(observed_stats, intrinsic_values, initial_price)
    history = abc.run(max_nr_populations=max_populations, minimum_epsilon=0.02)
    
    return history

if __name__ == "__main__":

    file_path = "/mnt/c/Users/Francesco/Desktop/FearModel/fundamental_bias.csv"
    intrinsic_values = []

    with open(file_path, mode="r") as file:
        reader = csv.reader(file)
        next(reader)  # Skip the header (column names)
        for row in reader:
            intrinsic_values.append(float(row[0]))

    initial_price = 144.64929199

    # Run parameter estimation
    history = run_parameter_estimation(
        intrinsic_values=intrinsic_values,
        initial_price=initial_price
        )