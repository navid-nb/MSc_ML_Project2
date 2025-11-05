"""
Constraint definitions for optimization.

Functions:
- create_equity_bounds() → cvxpy.Constraint
- create_max_drawdown_constraint(w_equity, hedge_ratio, R_worst) → cvxpy.Constraint
- create_hedge_budget_constraint(hedge_cost, w_equity, budget) → cvxpy.Constraint
- create_var_constraint(w_equity, sigma, hedge_payoff, var_limit) → cvxpy.Constraint
- create_turnover_constraint(w_new, w_old, limit) → cvxpy.Constraint
"""