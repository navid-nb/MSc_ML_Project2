"""
Main backtesting loop.

Functions:
- run_backtest(start_date, end_date, rebalance_freq='monthly') → results
- execute_single_rebalance(date, models, features, portfolio) → updated_portfolio
- generate_rebalance_dates(start_date, end_date, freq) → list[dates]
"""