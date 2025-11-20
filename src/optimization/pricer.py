import numpy as np
import pandas as pd
from scipy.stats import norm


class ScenarioPricer:
    """
    Prices options at the simulation horizon (T_horizon) for every simulated path.

    Crucial Feature:
    It does NOT use a flat volatility. It uses the Regime-Dependent 5-Factor Surface
    to estimate the implied volatility for that specific path's spot price.
    """

    def __init__(self, regime_stats: pd.DataFrame):
        # Store average surface betas per regime
        # regime_stats comes from the HMM output (grouped by regime_desc)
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
    ):  # e.g., 21
        """
        Returns a Matrix (n_sims x n_strikes) of Put Prices at the horizon.
        """
        n_sims = paths_S.shape[0]
        S_T = paths_S[:, -1]  # Spot at horizon

        # Time remaining at horizon
        T_rem = time_to_expiry_start - (horizon_days / 365.0)
        if T_rem <= 0:
            # Option expired
            return np.maximum(np.array(strikes)[:, None] - S_T, 0).T

        # Get Surface Parameters for the expected regime
        # (Assumption: We price using the surface of the regime we end up in.
        # For simplicity, we assume regime persistence or use the dominant regime)
        betas = self.surface_params.loc[regime_name]

        put_prices = np.zeros((n_sims, len(strikes)))

        for i, K in enumerate(strikes):
            # 1. Calculate Log-Moneyness for every path
            # M = ln(K / S_T) (Using S_T as proxy for Forward for speed)
            M = np.log(K / S_T)

            # 2. Predict Implied Volatility using 5-Factor Model
            # ln(IV) = B0 + B1*M + B2*M^2 + B3*T + B4*M*T
            # Note: Beta0 (Level) is usually dynamic.
            # We can use the Simulated Heston Vol to adjust Beta0?
            # Better approach: Use the Heston Vol path as the ATM Vol, and use Betas for Shape.

            # Adjusted Model: IV_path = Heston_Vol_T * Shape_Factor
            # Shape = exp(Beta1*M + Beta2*M^2 + ...)
            # We strip Beta0 from the surface and replace it with Heston Vol

            shape_log = (
                betas["beta1"] * M
                + betas["beta2"] * (M**2)
                + betas["beta3"] * T_rem
                + betas["beta4"] * (M * T_rem)
            )

            # Re-construct IV
            # Recall: Our Heston Vol 'paths_vol' is the ATM volatility proxy
            vol_T = paths_vol[:, -1] * np.exp(shape_log)

            # Cap volatility for numerical sanity (e.g., 5% to 300%)
            vol_T = np.clip(vol_T, 0.05, 3.0)

            # 3. Black-Scholes Pricing (Vectorized)
            put_prices[:, i] = self._black_scholes_put(S_T, K, T_rem, vol_T)

        return put_prices

    def _black_scholes_put(self, S, K, T, sigma, r=0.0):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
