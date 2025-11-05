"""
Performance metrics.

Functions:
- calculate_sharpe_ratio(returns, rf_rate) → float
- calculate_sortino_ratio(returns, rf_rate) → float
- calculate_max_drawdown(values) → float
- calculate_calmar_ratio(returns, max_dd) → float
- calculate_var(returns, confidence=0.95) → float
- calculate_cvar(returns, confidence=0.95) → float
- calculate_all_metrics(portfolio_returns) → dict
"""