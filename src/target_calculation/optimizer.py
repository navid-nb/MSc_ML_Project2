"""
Ex-post optimal hedge weight calculation.

This module implements the target variable calculation for the XGBoost model.
For each monthly rebalancing period, we find the hedge weight that would have
maximized the Sharpe Ratio (with hindsight - this is the training target).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from typing import Dict, Tuple
from tqdm import tqdm


def calculate_portfolio_values(
    spy_prices: np.ndarray,
    put_prices: np.ndarray,
    hedge_weight: float,
) -> np.ndarray:
    """
    Calculate daily portfolio values given a hedge weight.
    
    The portfolio starts with value 1.0, allocated as:
    - (1 - hedge_weight) to SPY
    - hedge_weight to put options
    
    Args:
        spy_prices: Array of daily SPY prices for the period
        put_prices: Array of daily put prices for the period
        hedge_weight: Fraction of portfolio allocated to puts (0 to 1)
        
    Returns:
        Array of daily portfolio values (normalized to start at 1.0)
    """
    if len(spy_prices) == 0 or len(put_prices) == 0:
        return np.array([1.0])
    
    if len(spy_prices) != len(put_prices):
        raise ValueError(
            f"spy_prices and put_prices must have same length. "
            f"Got {len(spy_prices)} and {len(put_prices)}"
        )
    
    # Clamp hedge_weight to valid range
    hedge_weight = np.clip(hedge_weight, 0.0, 1.0)
    
    # Initial portfolio value (normalized)
    V_0 = 1.0
    
    # Initial allocations
    spy_allocation = (1 - hedge_weight) * V_0
    put_allocation = hedge_weight * V_0
    
    # Number of units (fixed throughout the period)
    # Handle edge case where initial prices are zero
    if spy_prices[0] <= 0:
        return np.ones(len(spy_prices))  # Return flat if no valid SPY price
    
    n_spy = spy_allocation / spy_prices[0]
    
    if put_prices[0] > 0 and hedge_weight > 0:
        n_put = put_allocation / put_prices[0]
    else:
        n_put = 0.0
    
    # Calculate daily portfolio values
    portfolio_values = n_spy * spy_prices + n_put * put_prices
    
    return portfolio_values


def calculate_sharpe(
    portfolio_values: np.ndarray,
    rf_rate: float = 0.02,
) -> float:
    """
    Calculate the annualized Sharpe Ratio for a portfolio value series.
    
    Args:
        portfolio_values: array of daily portfolio values
        rf_rate: Annual risk-free rate (default: 2%)
        
    Returns:
        Annualized Sharpe Ratio
    """
    if len(portfolio_values) < 2:
        return 0.0
    
    # Calculate daily log returns
    returns = np.log(portfolio_values[1:] / portfolio_values[:-1])
    
    # Handle invalid returns (inf, nan)
    returns = returns[np.isfinite(returns)]
    
    if len(returns) == 0:
        return 0.0
    
    # Calculate statistics
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    # Handle zero volatility
    if sigma == 0 or not np.isfinite(sigma):
        return 0.0
    
    # Daily risk-free rate
    rf_daily = rf_rate / 252
    
    # Annualized Sharpe Ratio
    sharpe = (mu - rf_daily) / sigma * np.sqrt(252)
    
    # Clamp to reasonable range
    if not np.isfinite(sharpe):
        return 0.0
    
    return float(sharpe)


def find_optimal_hedge(
    spy_prices: np.ndarray,
    put_prices: np.ndarray,
    w_min: float = 0.0,
    w_max: float = 0.10,
    rf_rate: float = 0.02,
) -> Tuple[float, float]:
    """
    Find the hedge weight that maximizes the Sharpe Ratio for a period.
    
    Args:
        spy_prices: Array of daily SPY prices for the period
        put_prices: Array of daily put prices for the period
        w_min: Minimum hedge weight (default: 0.0)
        w_max: Maximum hedge weight (default: 0.10 = 10%)
        rf_rate: Annual risk-free rate for Sharpe calculation
        
    Returns:
        Tuple of (optimal_weight, optimal_sharpe)
    """
    # Validate inputs
    if len(spy_prices) < 2 or len(put_prices) < 2:
        return w_min, 0.0
    
    if np.any(put_prices <= 0):
        # If put has zero/negative prices, don't hedge
        values = calculate_portfolio_values(spy_prices, put_prices, 0.0)
        return 0.0, calculate_sharpe(values, rf_rate)
    
    def objective(w):
        """Negative Sharpe (for minimization)."""
        values = calculate_portfolio_values(spy_prices, put_prices, w)
        return -calculate_sharpe(values, rf_rate)
    
    try:
        # Use bounded scalar optimization
        result = minimize_scalar(
            objective,
            bounds=(w_min, w_max),
            method='bounded',
            options={'xatol': 1e-5}
        )
        
        if result.success:
            w_opt = float(result.x)
            sharpe_opt = float(-result.fun)
        else:
            # Fallback: try a few discrete values
            w_opt, sharpe_opt = _grid_search_fallback(
                spy_prices, put_prices, w_min, w_max, rf_rate
            )
    except Exception:
        # Fallback on any error
        w_opt, sharpe_opt = _grid_search_fallback(
            spy_prices, put_prices, w_min, w_max, rf_rate
        )
    
    return w_opt, sharpe_opt


def _grid_search_fallback(
    spy_prices: np.ndarray,
    put_prices: np.ndarray,
    w_min: float,
    w_max: float,
    rf_rate: float,
    n_points: int = 21,
) -> Tuple[float, float]:
    """
    Fallback grid search for optimal hedge weight.
    """
    weights = np.linspace(w_min, w_max, n_points)
    best_w = w_min
    best_sharpe = -np.inf
    
    for w in weights:
        values = calculate_portfolio_values(spy_prices, put_prices, w)
        sharpe = calculate_sharpe(values, rf_rate)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_w = w
    
    return best_w, best_sharpe


class TargetCalculator:
    """
    Calculate optimal hedge weights for all rebalancing periods.
    
    This class takes the price paths from Phase 1 and computes the
    ex-post optimal hedge weight (target variable) for each period.
    """
    
    def __init__(
        self,
        w_min: float = 0.0,
        w_max: float = 0.10,
        rf_rate: float = 0.02,
    ):
        """
        Initialize the target calculator.
        
        Args:
            w_min: Minimum hedge weight
            w_max: Maximum hedge weight
            rf_rate: Annual risk-free rate for Sharpe calculation
        """
        self.w_min = w_min
        self.w_max = w_max
        self.rf_rate = rf_rate
    
    def calculate_targets(
        self,
        price_paths: Dict[pd.Timestamp, pd.DataFrame],
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Calculate optimal hedge weights for all periods.
        
        Args:
            price_paths: Dictionary from PriceExtractor.extract_period_prices()
                        Maps rebal_date → DataFrame with [date, spy_price, put_price]
            verbose: Whether to show progress bar
            
        Returns:
            DataFrame with columns: [date, w_opt, sharpe_opt, spy_return, period_days]
        """
        results = []
        
        iterator = price_paths.items()
        if verbose:
            iterator = tqdm(list(iterator), desc="Calculating targets")
        
        for rebal_date, df in iterator:
            spy_prices = df["spy_price"].values
            put_prices = df["put_price"].values
            
            # Find optimal hedge weight
            w_opt, sharpe_opt = find_optimal_hedge(
                spy_prices, put_prices,
                w_min=self.w_min,
                w_max=self.w_max,
                rf_rate=self.rf_rate,
            )
            
            # Calculate SPY-only return for reference
            if len(spy_prices) >= 2 and spy_prices[0] > 0:
                spy_return = (spy_prices[-1] / spy_prices[0]) - 1
            else:
                spy_return = 0.0
            
            results.append({
                "date": rebal_date,
                "w_opt": w_opt,
                "sharpe_opt": sharpe_opt,
                "spy_return": spy_return,
                "period_days": len(df),
            })
        
        target_df = pd.DataFrame(results)
        target_df = target_df.sort_values("date").reset_index(drop=True)
        
        if verbose:
            self._print_summary(target_df)
            print(f"\n{'=' * 60}")
            print("SAMPLE TARGETS")
            print("=" * 60)
            print("\nFirst 10 periods:")
            print(target_df.head(10).to_string(index=False))

            print("\nLast 10 periods:")
            print(target_df.tail(10).to_string(index=False))
        
        return target_df
    
    def _print_summary(self, target_df: pd.DataFrame) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("TARGET CALCULATION SUMMARY")
        print("=" * 60)
        print(f"Total periods: {len(target_df)}")
        
        print(f"\nOptimal hedge weight (w_opt):")
        print(f"  Mean:   {target_df['w_opt'].mean():.4f} ({target_df['w_opt'].mean()*100:.2f}%)")
        print(f"  Median: {target_df['w_opt'].median():.4f} ({target_df['w_opt'].median()*100:.2f}%)")
        print(f"  Std:    {target_df['w_opt'].std():.4f}")
        print(f"  Min:    {target_df['w_opt'].min():.4f}")
        print(f"  Max:    {target_df['w_opt'].max():.4f}")
        
        # Count periods at boundaries
        at_min = (target_df['w_opt'] <= self.w_min + 0.001).sum()
        at_max = (target_df['w_opt'] >= self.w_max - 0.001).sum()
        print(f"\n  At minimum ({self.w_min}): {at_min} periods ({100*at_min/len(target_df):.1f}%)")
        print(f"  At maximum ({self.w_max}): {at_max} periods ({100*at_max/len(target_df):.1f}%)")
        
        print(f"\nOptimal Sharpe ratio:")
        print(f"  Mean: {target_df['sharpe_opt'].mean():.2f}")
        print(f"  Min:  {target_df['sharpe_opt'].min():.2f}")
        print(f"  Max:  {target_df['sharpe_opt'].max():.2f}")
    
    def validate(self, target_df: pd.DataFrame) -> dict:
        """
        Validate the calculated targets.
        
        Args:
            target_df: DataFrame from calculate_targets()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_periods": len(target_df),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing values
        if target_df["w_opt"].isna().any():
            n_missing = target_df["w_opt"].isna().sum()
            results["issues"].append(f"{n_missing} periods have missing w_opt")
            results["is_valid"] = False
        
        # Check bounds
        out_of_bounds = (
            (target_df["w_opt"] < self.w_min) | 
            (target_df["w_opt"] > self.w_max)
        ).sum()
        if out_of_bounds > 0:
            results["issues"].append(f"{out_of_bounds} periods have w_opt outside bounds")
            results["is_valid"] = False
        
        # Check for reasonable Sharpe values
        extreme_sharpe = (
            (target_df["sharpe_opt"] < -10) | 
            (target_df["sharpe_opt"] > 10)
        ).sum()
        if extreme_sharpe > 0:
            results["issues"].append(f"{extreme_sharpe} periods have extreme Sharpe values")
        
        # Check coverage by year
        target_df_copy = target_df.copy()
        target_df_copy["year"] = pd.to_datetime(target_df_copy["date"]).dt.year
        years = target_df_copy.groupby("year").size()
        
        for year, count in years.items():
            if count < 10:
                results["issues"].append(f"Year {year} has only {count} periods")

        print("=" * 60)
        print("VALIDATING TARGET DATA")
        print("=" * 60)

        # Check for extreme Sharpe values
        extreme_sharpe = target_df["sharpe_opt"].abs() > 10
        n_extreme = extreme_sharpe.sum()

        if n_extreme > 0:
            print(f" ️  Found {n_extreme} periods with extreme Sharpe values (|Sharpe| > 10):")
            print(target_df[extreme_sharpe][["date", "w_opt", "sharpe_opt", "spy_return"]])
            print("\nInvestigate these manually - may be legitimate crash months!")
        else:
            print(f"All {len(target_df)} periods have reasonable Sharpe values   ")

        validation = results
        if validation['issues']:  # noqa
            print(f"\nIssues found ({len(validation['issues'])}):")
            for issue in validation['issues'][:10]:
                print(f"  - {issue}")
            if len(validation['issues']) > 10:
                print(f"  ... and {len(validation['issues']) - 10} more")
        else:
            print("\nNo issues found!")

        return results

def w_opt_plot(target_df: pd.DataFrame) -> None:
    # Is the w_opt distribution normal?
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("DIAGNOSTIC: OPTIMAL HEDGE WEIGHT ANALYSIS")
    print("=" * 70)

    # 1. Distribution of w_opt
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Histogram of w_opt
    ax1 = axes[0, 0]
    ax1.hist(target_df["w_opt"] * 100, bins=20, edgecolor='black', alpha=0.7)
    ax1.set_xlabel("Optimal Hedge Weight (%)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Distribution of w_opt")
    ax1.axvline(x=0, color='red', linestyle='--', label='w=0')
    ax1.axvline(x=10, color='green', linestyle='--', label='w=10%')

    # Plot 2: w_opt over time
    ax2 = axes[0, 1]
    ax2.bar(target_df["date"], target_df["w_opt"] * 100, width=20, alpha=0.7)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Optimal Hedge Weight (%)")
    ax2.set_title("w_opt Over Time")

    # Plot 3: w_opt vs SPY return (should be negative correlation)
    ax3 = axes[1, 0]
    ax3.scatter(target_df["spy_return"] * 100, target_df["w_opt"] * 100, alpha=0.6)
    ax3.set_xlabel("SPY Monthly Return (%)")
    ax3.set_ylabel("Optimal Hedge Weight (%)")
    ax3.set_title("w_opt vs SPY Return (expect negative correlation)")
    ax3.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax3.axvline(x=0, color='gray', linestyle='-', linewidth=0.5)

    # Plot 4: Sharpe improvement from hedging
    ax4 = axes[1, 1]
    # Calculate what Sharpe would be with no hedge (w=0)
    no_hedge_sharpe = target_df["spy_return"] / target_df["spy_return"].std() * np.sqrt(12)  # Rough approximation
    sharpe_diff = target_df["sharpe_opt"] - no_hedge_sharpe
    ax4.bar(target_df["date"], sharpe_diff, width=20, alpha=0.7,
            color=['green' if x > 0 else 'red' for x in sharpe_diff])
    ax4.set_xlabel("Date")
    ax4.set_ylabel("Sharpe Improvement from Hedging")
    ax4.set_title("When Did Hedging Actually Help?")
    ax4.axhline(y=0, color='black', linewidth=1)

    plt.tight_layout()
    plt.show()

    # 2. Show months where hedging was most beneficial (w_opt > 5%)
    print("\n" + "=" * 70)
    print("MONTHS WHERE HEDGING WAS OPTIMAL (w_opt > 5%)")
    print("=" * 70)
    high_hedge = target_df[target_df["w_opt"] > 0.05].sort_values("w_opt", ascending=False)
    if len(high_hedge) > 0:
        for _, row in high_hedge.iterrows():
            print(
                f"  {row['date'].strftime('%Y-%m')}: w_opt={row['w_opt'] * 100:.1f}%, SPY return={row['spy_return'] * 100:+.1f}%, Sharpe={row['sharpe_opt']:.2f}")
    else:
        print("  No months with w_opt > 5%")

    # 3. Check crash months specifically
    print("\n" + "=" * 70)
    print("KNOWN CRASH MONTHS - DID MODEL FIND HIGH w_opt?")
    print("=" * 70)
    crash_months = ["2011-08", "2015-08", "2018-10", "2018-12", "2020-02", "2020-03", "2022-01", "2022-06", "2022-09"]
    target_df["year_month"] = target_df["date"].dt.strftime("%Y-%m")

    for crash in crash_months:
        match = target_df[target_df["year_month"] == crash]
        if len(match) > 0:
            row = match.iloc[0]
            status = "   GOOD" if row["w_opt"] > 0.05 else "✗ LOW" if row["w_opt"] < 0.02 else "~ OK"
            print(f"  {crash}: w_opt={row['w_opt'] * 100:.1f}%, SPY={row['spy_return'] * 100:+.1f}% {status}")
        else:
            print(f"  {crash}: No data")

    target_df = target_df.drop(columns=["year_month"])

    # 4. Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total periods: {len(target_df)}")
    print(
        f"w_opt = 0%: {(target_df['w_opt'] < 0.001).sum()} periods ({100 * (target_df['w_opt'] < 0.001).mean():.1f}%)")
    print(f"w_opt > 5%: {(target_df['w_opt'] > 0.05).sum()} periods ({100 * (target_df['w_opt'] > 0.05).mean():.1f}%)")
    print(
        f"w_opt = 10%: {(target_df['w_opt'] > 0.099).sum()} periods ({100 * (target_df['w_opt'] > 0.099).mean():.1f}%)")
    print(f"\nCorrelation(w_opt, SPY return): {target_df['w_opt'].corr(target_df['spy_return']):.3f}")
    print("  (Should be NEGATIVE - high hedge when returns are low)")
