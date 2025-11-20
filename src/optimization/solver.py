import cvxpy as cp
import numpy as np


class PortfolioOptimizer:
    """
    Solves for optimal weights (Stock vs Put) to maximize Sharpe under CVaR constraint.
    """

    def optimize(
        self,
        spy_returns: np.ndarray,
        put_returns: np.ndarray,
        cvar_limit: float = 0.05,
        confidence: float = 0.95,
    ):
        """
        Inputs:
           spy_returns: (N_sims,) array
           put_returns: (N_sims,) array
           cvar_limit: Maximum allowable CVaR (percentage loss, positive number)

        Returns:
           Optimal weight for Put (w_put). (w_spy = 1 - w_put)
        """

        # Variables
        # w = weight in Put (0 to 1)
        w = cp.Variable()

        # Portfolio Return Scenario Vector
        # Rp = (1-w)*r_spy + w*r_put
        # Rp = r_spy + w*(r_put - r_spy)
        ret_diff = put_returns - spy_returns
        Rp = spy_returns + w * ret_diff

        # Expected Return
        mu = cp.sum(Rp) / len(spy_returns)

        # CVaR Formulation (Rockafellar & Uryasev)
        # CVaR_alpha(x) = min { zeta + (1/(1-alpha)) * E[max(0, -Rp - zeta)] }
        # This requires auxiliary variables for each scenario if not careful.
        # For 10,000 scenarios, this is heavy.

        # Simpler approach for Sharpe maximization:
        # Maximize Mean Return subject to CVaR <= Limit

        # CVaR Constraint
        alpha = confidence
        N = len(spy_returns)
        zeta = cp.Variable()
        # Loss = -Rp
        losses = -Rp

        # The auxiliary variable u_i >= 0 and u_i >= loss_i - zeta
        u = cp.Variable(N)
        cvar = zeta + (1.0 / (N * (1 - alpha))) * cp.sum(u)

        constraints = [
            w >= 0,
            w <= 0.5,  # Constraint: Don't put more than 50% in options!
            u >= 0,
            u >= losses - zeta,
            cvar <= cvar_limit,
        ]

        # Objective: Maximize Return
        objective = cp.Maximize(mu)

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.ECOS)
        except:  # noqa
            prob.solve(solver=cp.SCS)

        if w.value is None:
            return 0.0

        return max(0.0, w.value)  # noqa
