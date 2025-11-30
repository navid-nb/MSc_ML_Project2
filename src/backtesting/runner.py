"""
Backtest runner for hedging strategy evaluation.

This module runs the full backtest simulation:
1. Initialize portfolio at start date
2. Loop through monthly rebalancing dates
3. Track daily portfolio values between rebalancings
4. Compare multiple strategies (Unhedged, Static, Dynamic)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Callable
from tqdm import tqdm
from dataclasses import dataclass

from src.backtesting.portfolio import HedgedPortfolio


@dataclass
class StrategyConfig:
    """Configuration for a backtesting strategy."""
    name: str
    get_hedge_weight: Callable[[pd.Timestamp], float]
    description: str = ""


class BacktestRunner:
    """
    Runs backtest simulation for a hedging strategy.
    
    Simulates monthly rebalancing with daily mark-to-market:
    1. At each rebalancing date: roll puts, adjust hedge weight
    2. Between rebalancing dates: track daily portfolio value
    
    Args:
        initial_value: Starting portfolio value
        min_equity_weight: Minimum SPY allocation (default: 0.95)
    """
    
    def __init__(
        self,
        initial_value: float = 100_000,
        min_equity_weight: float = 0.95,
        put_trade_commission: float = 0.0065,  # based on Interactive Brokers (commision for spy itself is zero)
    ):
        self.initial_value = initial_value
        self.min_equity_weight = min_equity_weight
        self.results: Dict[str, pd.DataFrame] = {}
        self.put_trade_commission = put_trade_commission
    
    def run(
        self,
        strategy_name: str,
        get_hedge_weight: Callable[[pd.Timestamp], float],
        price_paths: Dict[pd.Timestamp, pd.DataFrame],
        contract_schedule: pd.DataFrame,
        rebalancing_dates: pd.DatetimeIndex,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Run backtest for a single strategy.
        
        Args:
            strategy_name: Name of the strategy
            get_hedge_weight: Function that returns hedge weight for a given date
            price_paths: Dictionary mapping rebalancing dates to price DataFrames
            contract_schedule: DataFrame with selected contracts per rebalancing date
            rebalancing_dates: DatetimeIndex of rebalancing dates
            verbose: Whether to print progress
            
        Returns:
            DataFrame with daily portfolio values
        """
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"RUNNING BACKTEST: {strategy_name}")
            print("=" * 60)
        
        # Prepare contract schedule for lookup
        contract_df = contract_schedule.copy()
        if "rebal_date" in contract_df.columns:
            contract_df = contract_df.rename(columns={"rebal_date": "date"})
        contract_df["date"] = pd.to_datetime(contract_df["date"])
        contract_df = contract_df.set_index("date")
        
        # Get first rebalancing date and initial SPY price
        first_date = rebalancing_dates[0]
        first_prices = price_paths[first_date]
        initial_spy_price = first_prices.iloc[0]["spy_price"]
        
        # Initialize portfolio
        portfolio = HedgedPortfolio(
            initial_value=self.initial_value,
            initial_spy_price=initial_spy_price,
            min_equity_weight=self.min_equity_weight,
            put_commission=self.put_trade_commission,
        )
        
        # Track daily values
        daily_records = []
        
        # Iterate through rebalancing periods
        iterator = tqdm(enumerate(rebalancing_dates), total=len(rebalancing_dates), 
                       desc=strategy_name) if verbose else enumerate(rebalancing_dates)
        
        old_rebal_date = None
        for i, rebal_date in iterator:
            # Get prices for this period
            if rebal_date not in price_paths:
                continue
            
            period_prices = price_paths[rebal_date]
            
            # Get contract info
            if rebal_date not in contract_df.index:
                continue
            
            contract_info = contract_df.loc[rebal_date]
            new_put_price = contract_info.get("mid_price", contract_info.get("best_bid", 0))
            
            # Get old put price (from previous period's last day, if exists)
            # if i > 0 and portfolio.n_puts > 0:
            #     # Use the put price from the current period's first day for the old put
            #     old_put_price = period_prices.iloc[0].get("put_price", 0)
            # else:
            #     old_put_price = 0
            old_put_price = 0
            if old_rebal_date is not None and portfolio.n_puts > 0:
                old_period_prices= price_paths[old_rebal_date]
                old_put_price = old_period_prices.iloc[-1].get("put_price", 0)

            # Get target hedge weight
            hedge_weight = get_hedge_weight(rebal_date)
            
            # Rebalance on first day of period
            spy_price_rebal = period_prices.iloc[0]["spy_price"]
            portfolio.rebalance(
                date=rebal_date,
                spy_price=spy_price_rebal,
                old_put_price=old_put_price,
                new_put_price=new_put_price,
                target_hedge_weight=hedge_weight,
            )
            
            # Track daily values throughout the period
            for _, row in period_prices.iterrows():
                date = row["date"]
                spy_price = row["spy_price"]
                put_price = row.get("put_price", 0)
                
                # Mark to market
                snapshot = portfolio.mark_to_market(date, spy_price, put_price)
                
                daily_records.append({
                    "date": date,
                    "total_value": snapshot.total_value,
                    "spy_value": snapshot.spy_value,
                    "put_value": snapshot.put_value,
                    "cash": snapshot.cash,
                    "hedge_weight": snapshot.hedge_weight,
                    "spy_price": spy_price,
                    "strategy": strategy_name,
                })

            old_rebal_date = rebal_date
        
        # Create results DataFrame
        results_df = pd.DataFrame(daily_records)
        results_df["date"] = pd.to_datetime(results_df["date"])
        results_df = results_df.drop_duplicates(subset=["date"], keep="last")
        results_df = results_df.sort_values("date").reset_index(drop=True)
        
        # Calculate returns
        results_df["daily_return"] = results_df["total_value"].pct_change()
        results_df["cumulative_return"] = (1 + results_df["daily_return"]).cumprod() - 1
        
        # Store results
        self.results[strategy_name] = results_df
        
        if verbose:
            self._print_summary(strategy_name, results_df)
        
        return results_df
    
    def _print_summary(self, strategy_name: str, results_df: pd.DataFrame) -> None:
        """Print summary of backtest results."""
        print(f"\n{strategy_name} Summary:")
        print(f"  Period: {results_df['date'].min().strftime('%Y-%m-%d')} to {results_df['date'].max().strftime('%Y-%m-%d')}")
        print(f"  Trading days: {len(results_df)}")
        print(f"  Initial value: ${self.initial_value:,.0f}")
        print(f"  Final value: ${results_df['total_value'].iloc[-1]:,.0f}")
        print(f"  Total return: {results_df['cumulative_return'].iloc[-1]*100:.1f}%")
    
    def get_all_results(self) -> pd.DataFrame:
        """Combine all strategy results into single DataFrame."""
        if not self.results:
            return pd.DataFrame()
        
        return pd.concat(self.results.values(), ignore_index=True)


def run_strategy_comparison(
    price_paths: Dict[pd.Timestamp, pd.DataFrame],
    contract_schedule: pd.DataFrame,
    rebalancing_dates: pd.DatetimeIndex,
    predictions_df: pd.DataFrame = None,
    static_hedge_weight: float = 0.02,
    initial_value: float = 100_000,
    min_equity_weight: float = 0.95,
    put_trade_commission: float = 0.0065,  # based on Interactive Brokers (commission for SPY itself is zero)
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run backtest comparison for all three strategies.
    
    Strategies:
    1. Unhedged: 100% SPY, no puts
    2. Static Hedge: Fixed 2% put allocation
    3. Dynamic (XGBoost): Model-predicted hedge weights
    
    Args:
        price_paths: Dictionary mapping rebalancing dates to price DataFrames
        contract_schedule: DataFrame with selected contracts
        rebalancing_dates: DatetimeIndex of rebalancing dates
        predictions_df: XGBoost predictions (required for dynamic strategy)
        static_hedge_weight: Fixed hedge weight for static strategy
        initial_value: Starting portfolio value
        verbose: Whether to print progress
        
    Returns:
        Dictionary with results for each strategy
    """
    if verbose:
        print(f"\n{'=' * 60}")
        print("STRATEGY COMPARISON BACKTEST")
        print("=" * 60)
        print(f"Initial value: ${initial_value:,}")
        print(f"Static hedge weight: {static_hedge_weight*100:.1f}%")
    
    runner = BacktestRunner(initial_value=initial_value ,min_equity_weight=min_equity_weight, put_trade_commission=put_trade_commission)
    
    # Strategy 1: Unhedged (0% hedge)
    def unhedged_weight(date):
        return 0.0
    
    runner.run(
        strategy_name="Unhedged",
        get_hedge_weight=unhedged_weight,
        price_paths=price_paths,
        contract_schedule=contract_schedule,
        rebalancing_dates=rebalancing_dates,
        verbose=verbose,
    )
    
    # Strategy 2: Static Hedge (fixed weight)
    def static_weight(date):
        return static_hedge_weight
    
    runner.run(
        strategy_name="Static Hedge",
        get_hedge_weight=static_weight,
        price_paths=price_paths,
        contract_schedule=contract_schedule,
        rebalancing_dates=rebalancing_dates,
        verbose=verbose,
    )
    
    # Strategy 3: Dynamic (XGBoost predictions)
    if predictions_df is not None:
        pred_df = predictions_df.copy()
        pred_df["date"] = pd.to_datetime(pred_df["date"])
        pred_lookup = pred_df.set_index("date")["y_pred"].to_dict()
        
        def dynamic_weight(date):
            date = pd.to_datetime(date)
            return pred_lookup.get(date, static_hedge_weight)  # Fallback to static
        
        runner.run(
            strategy_name="Dynamic (XGBoost)",
            get_hedge_weight=dynamic_weight,
            price_paths=price_paths,
            contract_schedule=contract_schedule,
            rebalancing_dates=rebalancing_dates,
            verbose=verbose,
        )

    # Strategy 4: ideal senario using y_true (to check whether target values are makeing the output better)
    if predictions_df is not None:
        pred_df = predictions_df.copy()
        pred_df["date"] = pd.to_datetime(pred_df["date"])
        pred_lookup = pred_df.set_index("date")["y_true"].to_dict()
        
        def dynamic_weight(date):
            date = pd.to_datetime(date)
            return pred_lookup.get(date, static_hedge_weight)  # Fallback to static
        
        runner.run(
            strategy_name="Dynamic ideal (True Value/look ahead)",
            get_hedge_weight=dynamic_weight,
            price_paths=price_paths,
            contract_schedule=contract_schedule,
            rebalancing_dates=rebalancing_dates,
            verbose=verbose,
        )

    return runner.results


def plot_strategy_comparison(results: Dict[str, pd.DataFrame], title: str = None) -> None:
    """
    Plot comparison of strategy performance.
    
    Args:
        results: Dictionary with results for each strategy
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        "Unhedged": "#2E86AB",
        "Static Hedge": "#F18F01",
        "Dynamic (XGBoost)": "#A23B72",
    }
    
    # Plot 1: Portfolio Value Over Time
    ax1 = axes[0, 0]
    for strategy, df in results.items():
        ax1.plot(df["date"], df["total_value"], 
                label=strategy, color=colors.get(strategy, "gray"), linewidth=1.5)
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.set_title("Portfolio Value Over Time")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Plot 2: Cumulative Returns
    ax2 = axes[0, 1]
    for strategy, df in results.items():
        ax2.plot(df["date"], df["cumulative_return"] * 100, 
                label=strategy, color=colors.get(strategy, "gray"), linewidth=1.5)
    ax2.set_ylabel("Cumulative Return (%)")
    ax2.set_title("Cumulative Returns")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Plot 3: Drawdowns
    ax3 = axes[1, 0]
    for strategy, df in results.items():
        cummax = df["total_value"].cummax()
        drawdown = (df["total_value"] - cummax) / cummax * 100
        ax3.fill_between(df["date"], drawdown, 0, 
                        alpha=0.3, color=colors.get(strategy, "gray"), label=strategy)
        ax3.plot(df["date"], drawdown, color=colors.get(strategy, "gray"), linewidth=0.5)
    ax3.set_ylabel("Drawdown (%)")
    ax3.set_title("Drawdowns")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Plot 4: Hedge Weight Over Time (for hedged strategies)
    ax4 = axes[1, 1]
    for strategy, df in results.items():
        if strategy != "Unhedged" and "hedge_weight" in df.columns:
            ax4.plot(df["date"], df["hedge_weight"] * 100, 
                    label=strategy, color=colors.get(strategy, "gray"), linewidth=1, alpha=0.7)
    ax4.set_ylabel("Hedge Weight (%)")
    ax4.set_title("Hedge Weights Over Time")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.xaxis.set_major_locator(mdates.YearLocator())
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    if title is None:
        title = "Strategy Comparison"
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

