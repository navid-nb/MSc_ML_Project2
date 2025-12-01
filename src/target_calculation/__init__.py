"""
Target Calculation module for XGBoost hedging strategy (Phase 2).

This module contains components for:
- Task 2.1: Portfolio value calculation
- Task 2.2: Sharpe ratio calculation
- Task 2.3: Optimal hedge weight finder
- Task 2.4: Target variable calculation for all periods
"""

from src.target_calculation.optimizer import (
    calculate_portfolio_values,
    calculate_sharpe,
    find_optimal_hedge,
    TargetCalculator,
    w_opt_plot,
)

__all__ = [
    "calculate_portfolio_values",
    "calculate_sharpe",
    "find_optimal_hedge",
    "TargetCalculator",
]

