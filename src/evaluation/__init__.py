"""
Evaluation module for XGBoost hedging strategy (Phase 6).

This module contains components for:
- Task 6.1: Performance metrics calculation
- Task 6.2: Strategy visualizations
- Task 6.3: Summary report generation
"""

from src.evaluation.metrics import (
    calculate_metrics,
    calculate_max_drawdown,
    calculate_rolling_sharpe,
    compare_strategies,
)
from src.evaluation.visualizations import (
    plot_cumulative_returns,
    plot_drawdowns,
    plot_rolling_sharpe,
    plot_hedge_weights,
    create_full_report,
)

__all__ = [
    # Metrics
    "calculate_metrics",
    "calculate_max_drawdown",
    "calculate_rolling_sharpe",
    "compare_strategies",
    # Visualizations
    "plot_cumulative_returns",
    "plot_drawdowns",
    "plot_rolling_sharpe",
    "plot_hedge_weights",
    "create_full_report",
]

