"""
Main portfolio optimization engine using cvxpy.

Functions:
- solve_optimization(vol_forecast, tail_prob, option_prices, constraints) → (w_equity, put_params)
- optimize_continuous_relaxation(inputs) → (w_equity, delta_cont, maturity_cont, hedge_ratio)
- discretize_solution(delta_cont, maturity_cont) → (delta_discrete, maturity_discrete)
"""