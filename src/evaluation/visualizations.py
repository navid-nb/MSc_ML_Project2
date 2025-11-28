"""
Visualization functions for strategy evaluation.

Creates publication-ready plots:
- Cumulative returns comparison
- Drawdown analysis
- Rolling Sharpe ratios
- Hedge weight evolution
- Feature importance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, Optional

from src.evaluation.metrics import calculate_rolling_sharpe


# Color scheme for strategies
STRATEGY_COLORS = {
    "Unhedged": "#2E86AB",
    "Static Hedge": "#F18F01", 
    "Dynamic (XGBoost)": "#A23B72",
}

# Crisis periods to highlight
CRISIS_PERIODS = [
    ("2020-02-20", "2020-03-23", "COVID Crash"),
    ("2022-01-03", "2022-10-12", "2022 Bear Market"),
]


def plot_cumulative_returns(
    results: Dict[str, pd.DataFrame],
    log_scale: bool = False,
    highlight_crises: bool = True,
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """
    Plot cumulative returns for all strategies.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        log_scale: Use log scale on y-axis
        highlight_crises: Shade crisis periods
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot each strategy
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        
        # Normalize to start at 1
        normalized = df["total_value"] / df["total_value"].iloc[0]
        
        ax.plot(df["date"], normalized, label=strategy, 
               color=color, linewidth=1.5)
    
    # Highlight crisis periods
    if highlight_crises:
        for start, end, label in CRISIS_PERIODS:
            ax.axvspan(pd.to_datetime(start), pd.to_datetime(end), 
                      alpha=0.15, color="red", label=label if start == CRISIS_PERIODS[0][0] else "")
    
    # Formatting
    ax.set_ylabel("Cumulative Return (normalized to 1)")
    ax.set_xlabel("Date")
    ax.set_title("Cumulative Returns Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    
    if log_scale:
        ax.set_yscale("log")
    
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    plt.tight_layout()
    return fig


def plot_drawdowns(
    results: Dict[str, pd.DataFrame],
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """
    Plot drawdowns for all strategies.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        
        # Calculate drawdown
        cummax = df["total_value"].cummax()
        drawdown = (df["total_value"] - cummax) / cummax * 100
        
        ax.fill_between(df["date"], drawdown, 0, 
                       alpha=0.3, color=color, label=strategy)
        ax.plot(df["date"], drawdown, color=color, linewidth=0.5)
    
    # Formatting
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_title("Drawdown Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="black", linewidth=0.5)
    
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    plt.tight_layout()
    return fig


def plot_rolling_sharpe(
    results: Dict[str, pd.DataFrame],
    window: int = 252,
    rf_rate: float = 0.02,
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """
    Plot rolling Sharpe ratio for all strategies.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        window: Rolling window in days
        rf_rate: Annual risk-free rate
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        
        returns = df["daily_return"]
        rolling_sharpe = calculate_rolling_sharpe(returns, window=window, rf_rate=rf_rate)
        
        ax.plot(df["date"], rolling_sharpe, label=strategy, 
               color=color, linewidth=1.2)
    
    # Reference lines
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.axhline(y=1, color="green", linestyle="--", linewidth=0.5, alpha=0.5, label="Sharpe = 1")
    ax.axhline(y=-1, color="red", linestyle="--", linewidth=0.5, alpha=0.5)
    
    # Formatting
    ax.set_ylabel(f"Rolling Sharpe Ratio ({window}-day)")
    ax.set_xlabel("Date")
    ax.set_title(f"Rolling Sharpe Ratio (1-Year Window)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-3, 4)
    
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    plt.tight_layout()
    return fig


def plot_hedge_weights(
    results: Dict[str, pd.DataFrame],
    vix_df: Optional[pd.DataFrame] = None,
    figsize: tuple = (12, 8),
) -> plt.Figure:
    """
    Plot hedge weights over time with optional VIX overlay.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        vix_df: Optional VIX data for context
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    
    # Top plot: Hedge weights
    ax1 = axes[0]
    for strategy, df in results.items():
        if strategy == "Unhedged":
            continue
        color = STRATEGY_COLORS.get(strategy, "gray")
        
        # Resample to monthly for clarity
        df_monthly = df.resample("ME", on="date").last()
        ax1.plot(df_monthly.index, df_monthly["hedge_weight"] * 100, 
                label=strategy, color=color, linewidth=1.5, marker="o", markersize=3)
    
    ax1.set_ylabel("Hedge Weight (%)")
    ax1.set_title("Hedge Weight Comparison", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, None)
    
    # Bottom plot: VIX for context
    ax2 = axes[1]
    if vix_df is not None:
        vix_df = vix_df.copy()
        vix_df["date"] = pd.to_datetime(vix_df["date"])
        ax2.plot(vix_df["date"], vix_df["vix"], color="#666666", linewidth=0.8)
        ax2.fill_between(vix_df["date"], vix_df["vix"], alpha=0.3, color="#666666")
        ax2.axhline(y=20, color="orange", linestyle="--", linewidth=0.5, label="VIX = 20")
        ax2.axhline(y=30, color="red", linestyle="--", linewidth=0.5, label="VIX = 30")
    else:
        # If no VIX, show SPY price from one of the results
        first_result = list(results.values())[0]
        ax2.plot(first_result["date"], first_result["spy_price"], 
                color="#666666", linewidth=0.8)
    
    ax2.set_ylabel("VIX" if vix_df is not None else "SPY Price")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    plt.tight_layout()
    return fig


def plot_prediction_scatter(
    predictions_df: pd.DataFrame,
    figsize: tuple = (8, 8),
) -> plt.Figure:
    """
    Plot predicted vs actual hedge weights.
    
    Args:
        predictions_df: DataFrame with y_true and y_pred columns
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    y_true = predictions_df["y_true"]
    y_pred = predictions_df["y_pred"]
    
    # Scatter plot
    ax.scatter(y_true * 100, y_pred * 100, alpha=0.6, color="#A23B72", s=50)
    
    # 45-degree line
    min_val = min(y_true.min(), y_pred.min()) * 100
    max_val = max(y_true.max(), y_pred.max()) * 100
    ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1, label="Perfect prediction")
    
    # R² annotation
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    ax.annotate(f"$R^2$ = {r2:.3f}", xy=(0.05, 0.95), xycoords="axes fraction",
               fontsize=12, ha="left", va="top",
               bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    
    # Formatting
    ax.set_xlabel("Actual Hedge Weight (%)")
    ax.set_ylabel("Predicted Hedge Weight (%)")
    ax.set_title("Predicted vs Actual Hedge Weight", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    
    plt.tight_layout()
    return fig


def create_full_report(
    results: Dict[str, pd.DataFrame],
    predictions_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    figsize: tuple = (16, 20),
) -> plt.Figure:
    """
    Create a comprehensive multi-panel report figure.
    
    Args:
        results: Dictionary mapping strategy names to results DataFrames
        predictions_df: Optional XGBoost predictions
        vix_df: Optional VIX data
        figsize: Figure size
        
    Returns:
        Matplotlib figure with 6 panels
    """
    fig = plt.figure(figsize=figsize)
    
    # Create subplot grid
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.25)
    
    # Panel 1: Cumulative Returns
    ax1 = fig.add_subplot(gs[0, 0])
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        normalized = df["total_value"] / df["total_value"].iloc[0]
        ax1.plot(df["date"], normalized, label=strategy, color=color, linewidth=1.5)
    ax1.set_ylabel("Cumulative Return")
    ax1.set_title("(a) Cumulative Returns", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Panel 2: Drawdowns
    ax2 = fig.add_subplot(gs[0, 1])
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        cummax = df["total_value"].cummax()
        drawdown = (df["total_value"] - cummax) / cummax * 100
        ax2.fill_between(df["date"], drawdown, 0, alpha=0.3, color=color, label=strategy)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("(b) Drawdowns", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Panel 3: Rolling Sharpe
    ax3 = fig.add_subplot(gs[1, 0])
    for strategy, df in results.items():
        color = STRATEGY_COLORS.get(strategy, "gray")
        rolling_sharpe = calculate_rolling_sharpe(df["daily_return"], window=252)
        ax3.plot(df["date"], rolling_sharpe, label=strategy, color=color, linewidth=1.2)
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax3.axhline(y=1, color="green", linestyle="--", linewidth=0.5, alpha=0.5)
    ax3.set_ylabel("Rolling Sharpe (1Y)")
    ax3.set_title("(c) Rolling Sharpe Ratio", fontsize=12, fontweight="bold")
    ax3.legend(loc="lower left", fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(-3, 4)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Panel 4: Hedge Weights
    ax4 = fig.add_subplot(gs[1, 1])
    for strategy, df in results.items():
        if strategy == "Unhedged":
            continue
        color = STRATEGY_COLORS.get(strategy, "gray")
        df_monthly = df.resample("ME", on="date").last()
        ax4.plot(df_monthly.index, df_monthly["hedge_weight"] * 100, 
                label=strategy, color=color, linewidth=1.2, marker=".", markersize=4)
    ax4.set_ylabel("Hedge Weight (%)")
    ax4.set_title("(d) Hedge Weight Over Time", fontsize=12, fontweight="bold")
    ax4.legend(loc="upper right", fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Panel 5: Predicted vs Actual (if predictions available)
    ax5 = fig.add_subplot(gs[2, 0])
    if predictions_df is not None:
        y_true = predictions_df["y_true"]
        y_pred = predictions_df["y_pred"]
        ax5.scatter(y_true * 100, y_pred * 100, alpha=0.6, color="#A23B72", s=40)
        min_val, max_val = min(y_true.min(), y_pred.min()) * 100, max(y_true.max(), y_pred.max()) * 100
        ax5.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        ax5.annotate(f"$R^2$ = {r2:.3f}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=11)
    ax5.set_xlabel("Actual Hedge Weight (%)")
    ax5.set_ylabel("Predicted Hedge Weight (%)")
    ax5.set_title("(e) Predicted vs Actual", fontsize=12, fontweight="bold")
    ax5.grid(True, alpha=0.3)
    
    # Panel 6: VIX context
    ax6 = fig.add_subplot(gs[2, 1])
    if vix_df is not None:
        vix_df = vix_df.copy()
        vix_df["date"] = pd.to_datetime(vix_df["date"])
        ax6.plot(vix_df["date"], vix_df["vix"], color="#666666", linewidth=0.8)
        ax6.fill_between(vix_df["date"], vix_df["vix"], alpha=0.3, color="#666666")
        ax6.axhline(y=20, color="orange", linestyle="--", linewidth=0.5)
        ax6.axhline(y=30, color="red", linestyle="--", linewidth=0.5)
    ax6.set_xlabel("Date")
    ax6.set_ylabel("VIX")
    ax6.set_title("(f) VIX (Market Volatility)", fontsize=12, fontweight="bold")
    ax6.grid(True, alpha=0.3)
    ax6.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    fig.suptitle("XGBoost Dynamic Hedging Strategy - Performance Report", 
                fontsize=16, fontweight="bold", y=0.995)
    
    plt.tight_layout()
    return fig

