"""
Option pricing and Greeks.

Functions:
- get_put_premium(df_opprcd, date, delta, maturity) → float
- calculate_put_payoff(strike, spot_price) → float
- interpolate_option_price(df_opprcd, delta, maturity) → float
- estimate_option_cost(notional, premium, maturity) → float
"""