"""
Performance metrics for strategy evaluation.

Calculates key metrics:
- Total and annualized returns
- Volatility
- Sharpe ratio
- Maximum drawdown
- Win rate
- Calmar ratio
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


def calculate_max_drawdown(values: np.ndarray) -> float:
    """
    Calculate maximum drawdown from peak.
    
    Args:
        values: Array of portfolio values
        
    Returns:
        Maximum drawdown as negative fraction (e.g., -0.35 for 35% drawdown)
    """
    peak = np.maximum.accumulate(values)
    drawdown = (values - peak) / peak
    return float(drawdown.min())


def calculate_rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    rf_rate: float = 0.02,
) -> pd.Series:
    """
    Calculate rolling Sharpe ratio.
    
    Args:
        returns: Daily returns series
        window: Rolling window in days (default: 252 = 1 year)
        rf_rate: Annual risk-free rate
        
    Returns:
        Series of rolling Sharpe ratios
    """
    daily_rf = rf_rate / 252
    excess_returns = returns - daily_rf
    
    rolling_mean = excess_returns.rolling(window=window).mean() * 252
    rolling_std = returns.rolling(window=window).std() * np.sqrt(252)
    
    return rolling_mean / rolling_std


def calculate_metrics(
    df: pd.DataFrame,
    rf_rate: float = 0.02,
    value_col: str = "total_value",
    return_col: str = "daily_return",
) -> Dict[str, Any]:
    """
    Calculate comprehensive performance metrics for a strategy.
    
    Args:
        df: DataFrame with portfolio values and returns
        rf_rate: Annual risk-free rate
        value_col: Column name for portfolio values
        return_col: Column name for daily returns
        
    Returns:
        Dictionary of performance metrics
    """
    values = df[value_col].values
    returns = df[return_col].dropna().values
    
    # Basic stats
    n_days = len(returns)
    n_years = n_days / 252
    
    # Returns
    total_return = (values[-1] / values[0]) - 1
    ann_return = (1 + total_return) ** (1 / n_years) - 1
    
    # Volatility
    daily_vol = np.std(returns)
    ann_vol = daily_vol * np.sqrt(252)
    
    # Sharpe ratio
    daily_rf = rf_rate / 252
    excess_return = np.mean(returns) - daily_rf
    sharpe = (excess_return * 252) / ann_vol if ann_vol > 0 else 0
    
    # Sortino ratio (downside deviation)
    downside_returns = returns[returns < 0]
    downside_vol = np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else ann_vol
    sortino = (ann_return - rf_rate) / downside_vol if downside_vol > 0 else 0
    
    # Maximum drawdown
    max_dd = calculate_max_drawdown(values)
    
    # Calmar ratio (return / max drawdown)
    calmar = abs(ann_return / max_dd) if max_dd != 0 else 0
    
    # Win rate
    win_rate = np.mean(returns > 0)
    
    # Profit factor
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    profit_factor = gains / losses if losses > 0 else np.inf
    
    # Skewness and kurtosis
    skewness = pd.Series(returns).skew()
    kurtosis = pd.Series(returns).kurtosis()
    
    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "trading_days": n_days,
        "years": n_years,
    }


def compare_strategies(
    results: Dict[str, pd.DataFrame],
    rf_rate: float = 0.02,
) -> pd.DataFrame:
    """
    Compare performance metrics across multiple strategies.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        rf_rate: Annual risk-free rate
        
    Returns:
        DataFrame with metrics for each strategy
    """
    metrics_list = []
    
    for strategy_name, df in results.items():
        metrics = calculate_metrics(df, rf_rate=rf_rate)
        metrics["strategy"] = strategy_name
        metrics_list.append(metrics)
    
    comparison_df = pd.DataFrame(metrics_list)
    comparison_df = comparison_df.set_index("strategy")
    
    # Reorder columns for readability
    col_order = [
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "calmar_ratio",
        "win_rate",
        "profit_factor",
        "skewness",
        "kurtosis",
        "trading_days",
        "years",
    ]
    comparison_df = comparison_df[[c for c in col_order if c in comparison_df.columns]]
    
    return comparison_df


def format_metrics_table(comparison_df: pd.DataFrame) -> str:
    """
    Format metrics comparison as a nice table string.
    
    Args:
        comparison_df: DataFrame from compare_strategies()
        
    Returns:
        Formatted string table
    """
    formatters = {
        "total_return": lambda x: f"{x*100:+.1f}%",
        "annualized_return": lambda x: f"{x*100:+.1f}%",
        "annualized_volatility": lambda x: f"{x*100:.1f}%",
        "sharpe_ratio": lambda x: f"{x:.2f}",
        "sortino_ratio": lambda x: f"{x:.2f}",
        "max_drawdown": lambda x: f"{x*100:.1f}%",
        "calmar_ratio": lambda x: f"{x:.2f}",
        "win_rate": lambda x: f"{x*100:.1f}%",
        "profit_factor": lambda x: f"{x:.2f}",
        "skewness": lambda x: f"{x:.2f}",
        "kurtosis": lambda x: f"{x:.2f}",
    }
    
    # Create formatted copy
    formatted = comparison_df.copy()
    for col, fmt in formatters.items():
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(fmt)
    
    return formatted.to_string()

