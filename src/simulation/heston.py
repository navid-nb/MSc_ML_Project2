import numpy as np
import pandas as pd


class HestonSimulator:
    """
    Simulates future Spot Prices and Volatility using a Regime-Switching Heston Model.
    Includes a Kalman Filter to estimate 'True' Spot Variance from noisy Realized Volatility.
    """

    def __init__(self) -> None:
        self.regime_params = {}

    @staticmethod
    def _kalman_filter_variance(observed_rv: np.ndarray) -> np.ndarray:
        """
        Applies a Linear Kalman Filter to estimate true spot variance v_t from noisy RV.

        Model: Local Level (Random Walk)
        State: v_t = v_{t-1} + Process_Noise (Q)
        Meas:  RV_t^2 = v_t + Measurement_Noise (R)
        """
        # Observations: Realized Variance (Vol^2)
        y = observed_rv**2
        n = len(y)

        # Initialize State (v_t) and Error Covariance (P)
        v_est = np.zeros(n)
        P = np.zeros(n)

        # Initial Guesses (Start at the first observation)
        v_est[0] = y[0]
        P[0] = 1.0

        # Kalman Parameters (Tuned for Daily Data)
        # Q: Process Variance. How much does true variance wander day-to-day?
        Q = 1e-5
        # R: Measurement Variance. How noisy is RV vs True Variance?
        R = 1e-4

        for t in range(1, n):
            # 1. predict step (Random Walk Assumption)
            v_pred = v_est[t - 1]
            P_pred = P[t - 1] + Q

            # 2. update step
            K = P_pred / (P_pred + R)  # Kalman Gain
            v_est[t] = v_pred + K * (y[t] - v_pred)
            P[t] = (1 - K) * P_pred

        # Return filtered volatility (sqrt of variance)
        # Clip to avoid negative variance issues during warmup
        return np.sqrt(np.maximum(v_est, 1e-6))

    def calibrate(self, regime_df: pd.DataFrame, price_history: pd.DataFrame):
        """
        Estimates Heston parameters using Kalman-Filtered Variance.
        """
        print(
            f"\n{'=' * 60}\nCALIBRATING HESTON PARAMETERS (KALMAN FILTERED)\n{'=' * 60}"
        )

        # 1. prepare returns
        px = price_history[["date", "close"]].copy()
        px["date"] = pd.to_datetime(px["date"])
        px = px.sort_values("date")
        px["log_ret"] = np.log(px["close"] / px["close"].shift(1))

        # 2. merge and filter
        df = pd.merge(regime_df, px[["date", "log_ret"]], on="date", how="inner")

        # Apply Kalman Filter Globally (Preserves trend continuity across regimes)
        print("Applying Kalman Filter to smooth Realized Volatility...")
        df["true_vol"] = self._kalman_filter_variance(df["rvol"].values)

        unique_regimes = df["regime_desc"].unique()

        for regime in unique_regimes:
            subset = df[df["regime_desc"] == regime].copy()

            # heston parameters

            # A. Theta (long run variance)
            # We use the filtered variance, which removes microstructure noise
            subset["variance"] = subset["true_vol"] ** 2
            theta = subset["variance"].mean()

            # B. Xi (vol of vol)
            # Std dev of the variance process
            # We multiply by 2.0 as a heuristic for continuous time scaling
            xi = subset["variance"].std() * 2.0

            # C. Rho (correlation)
            # Correlation between Stock Returns and Variance Changes
            var_diff = subset["variance"].diff()
            rho = subset["log_ret"].corr(var_diff)

            if np.isnan(rho):
                rho = -0.7

            # D. Kappa (mean reversion)
            # Fixed assumption
            kappa = 3.0

            self.regime_params[regime] = {
                "theta": theta,
                "xi": xi,
                "rho": rho,
                "kappa": kappa,
            }

            print(
                f"Regime: {regime:<15} | Theta: {theta:.4f} | Rho: {rho:.4f} | Xi: {xi:.4f}"
            )

    def run(
        self,
        current_price: float,
        current_vol: float,
        regime_name: str,
        days: int = 21,
        n_sims: int = 10000,
        mu: float = 0.08,  # Equity Risk Premium (Drift)
    ):
        params = self.regime_params.get(regime_name)
        if not params:
            print(f"Warning: Regime '{regime_name}' not found. Using defaults.")
            params = {"theta": 0.04, "xi": 0.5, "rho": -0.7, "kappa": 3.0}

        dt = 1 / 252

        # Arrays: (n_sims, time_steps)
        S = np.zeros((n_sims, days + 1))
        v = np.zeros((n_sims, days + 1))

        S[:, 0] = current_price
        v[:, 0] = current_vol**2

        rho = params["rho"]
        sqrt_one_minus_rho2 = np.sqrt(1 - rho**2)

        for t in range(1, days + 1):
            Z1 = np.random.normal(size=n_sims)
            Z2 = np.random.normal(size=n_sims)

            dW_S = Z1 * np.sqrt(dt)
            dW_v = (rho * Z1 + sqrt_one_minus_rho2 * Z2) * np.sqrt(dt)

            S_t = S[:, t - 1]
            v_t = np.maximum(v[:, t - 1], 0)
            vol_t = np.sqrt(v_t)

            # Spot Update with Drift
            drift_S = mu * S_t * dt
            diffusion_S = S_t * vol_t * dW_S
            S[:, t] = S_t + drift_S + diffusion_S

            # Variance Update (Heston)
            drift_v = params["kappa"] * (params["theta"] - v_t) * dt
            diffusion_v = params["xi"] * vol_t * dW_v
            v_next = v_t + drift_v + diffusion_v

            # Reflection/Truncation for non-negative variance
            v[:, t] = np.maximum(v_next, 1e-6)

        return S, np.sqrt(v)
