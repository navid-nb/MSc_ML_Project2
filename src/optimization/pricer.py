import numpy as np
import pandas as pd
from scipy.stats import norm


class ScenarioPricer:
    """
    Prices options at the simulation horizon (T_horizon) for every simulated path.
    It uses the Regime-Dependent 5-Factor Surface instead of flat volatility
    to estimate the implied volatility for that specific path's spot price.
    """

    def __init__(self, regime_stats: pd.DataFrame):
        # store average surface betas per regime
        self.surface_params = regime_stats.set_index("regime_desc")[
            ["beta0", "beta1", "beta2", "beta3", "beta4"]
        ]

    def price_puts_on_paths(
        self,
        paths_S: np.ndarray,
        paths_vol: np.ndarray,
        strikes: list[float],
        regime_name: str,
        time_to_expiry_start: float,  # e.g., 60/365
        horizon_days: int = 21,
    ):
        """Returns a Matrix (n_sims x n_strikes) of Put Prices at the horizon."""
        n_sims = paths_S.shape[0]
        S_T = paths_S[:, -1]  # spot at horizon

        # time remaining at horizon
        T_rem = time_to_expiry_start - (horizon_days / 365.0)
        if T_rem <= 0:
            # option expired
            return np.maximum(np.array(strikes)[:, None] - S_T, 0).T

        # get surface parameters for the expected regime
        betas = self.surface_params.loc[regime_name]

        put_prices = np.zeros((n_sims, len(strikes)))

        for i, K in enumerate(strikes):
            # 1. Calculate Log-Moneyness for every path
            M = np.log(K / S_T)

            # 2. Predict Implied Volatility using 5-Factor Model
            shape_log = (
                betas["beta1"] * M
                + betas["beta2"] * (M**2)
                + betas["beta3"] * T_rem
                + betas["beta4"] * (M * T_rem)
            )

            # re-construct IV
            # Heston vol 'paths_vol' is the ATM volatility proxy
            vol_T = paths_vol[:, -1] * np.exp(shape_log)

            # cap volatility (5% to 300%)
            vol_T = np.clip(vol_T, 0.05, 3.0)

            # 3. black-scholes pricing
            put_prices[:, i] = self._black_scholes_put(S_T, K, T_rem, vol_T)

        return put_prices

    @staticmethod
    def _black_scholes_put(S, K, T, sigma, r=0.0):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
