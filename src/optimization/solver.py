import cvxpy as cp
import numpy as np


class PortfolioOptimizer:
    """
    Solves for optimal weights (Stock vs Put) to maximize Sharpe under CVaR constraint.
    """

    @staticmethod
    def optimize(
        spy_returns: np.ndarray,
        put_returns: np.ndarray,
        cvar_limit: float = 0.05,
        confidence: float = 0.95,
    ) -> float:
        """
        Inputs:
           spy_returns: (N_sims,) array
           put_returns: (N_sims,) array
           cvar_limit: Maximum allowable CVaR (percentage loss, positive number)

        Returns:
           Optimal weight for Put (w_put). (w_spy = 1 - w_put)
        """

        # Variables
        w = cp.Variable()

        # portfolio return scenario vector
        ret_diff = put_returns - spy_returns
        Rp = spy_returns + w * ret_diff

        # expected return
        mu = cp.sum(Rp) / len(spy_returns)

        # CVaR Constraint
        alpha = confidence
        N = len(spy_returns)
        zeta = cp.Variable()
        losses = -Rp

        # the auxiliary variable u_i >= 0 and u_i >= loss_i - zeta
        u = cp.Variable(N)
        cvar = zeta + (1.0 / (N * (1 - alpha))) * cp.sum(u)

        constraints = [
            w >= 0,
            w <= 0.5,
            u >= 0,
            u >= losses - zeta,
            cvar <= cvar_limit,
        ]

        # objective: maximize return
        objective = cp.Maximize(mu)

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.ECOS)
        except:  # noqa
            prob.solve(solver=cp.SCS)

        if w.value is None:
            return 0.0

        return max(0.0, w.value)  # noqa
