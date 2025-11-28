"""
Backtesting module for XGBoost hedging strategy (Phase 5).

This module contains components for:
- Task 5.1: HedgedPortfolio class
- Task 5.2: BacktestRunner
- Task 5.3: Strategy comparison
"""

from src.backtesting.portfolio import HedgedPortfolio
from src.backtesting.runner import (
    BacktestRunner,
    run_strategy_comparison,
    plot_strategy_comparison,
)

__all__ = [
    "HedgedPortfolio",
    "BacktestRunner",
    "run_strategy_comparison",
    "plot_strategy_comparison",
]

