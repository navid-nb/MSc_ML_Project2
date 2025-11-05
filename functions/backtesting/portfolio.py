"""
Portfolio tracking and P&L calculation.

Classes:
- Portfolio(initial_value, initial_weights)

Methods:
- update_weights(new_equity_weight)
- buy_put_option(delta, maturity, notional, premium)
- calculate_daily_pnl(equity_return, put_pnl, rf_rate) → float
- get_current_value() → float
- get_history() → DataFrame
"""