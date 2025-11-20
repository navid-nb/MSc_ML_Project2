import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from tqdm import tqdm


class SurfaceModeler:
    """Fits the Goncalves & Guidolin 5-Factor Model with Bayesian Regularization."""

    def run(self, universe: pd.DataFrame) -> pd.DataFrame:
        print(f"\n{'=' * 60}\nMODELING IV SURFACE (BAYESIAN RIDGE)\n{'=' * 60}")

        # 1. prepare features
        data = self._prepare_features(universe)

        # 2. fit daily surfaces
        betas = self._fit_daily_surfaces(data)

        # 3. validate
        self._print_stats(betas)

        return betas

    @staticmethod
    def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # target: log implied volatility
        df["log_iv"] = np.log(df["impl_volatility"])

        # features: polynomials
        df["M"] = df["log_moneyness"]
        df["M2"] = df["M"] ** 2
        df["T"] = df["T"]
        df["MT"] = df["M"] * df["T"]

        # weights: inverse spread (capped for stability)
        spread = df["best_offer"] - df["best_bid"]
        spread = spread.replace(0, 0.01)
        df["weight"] = 1.0 / spread

        return df

    @staticmethod
    def _fit_daily_surfaces(df: pd.DataFrame) -> pd.DataFrame:
        dates = df["date"].unique()
        results = []

        # features list (no constant needed, bayesian ridge handles intercept)
        feature_cols = ["M", "M2", "T", "MT"]

        # initialize solver
        # fit_intercept=True calculates Beta0 automatically
        model = BayesianRidge(fit_intercept=True, compute_score=True)

        for date in tqdm(dates, desc="Calibrating Surfaces"):
            day_data = df[df["date"] == date]

            # minimum liquidity check
            if len(day_data) < 10:
                continue

            y = day_data["log_iv"].values
            X = day_data[feature_cols].values
            w = day_data["weight"].values

            # fit with weights
            model.fit(X, y, sample_weight=w)

            # extract coefficients
            coefs = model.coef_
            intercept = model.intercept_

            # score (R^2 equivalent)
            score = model.score(X, y)

            record = {
                "date": date,
                "beta0": intercept,  # Level
                "beta1": coefs[0],  # Skew
                "beta2": coefs[1],  # Smile
                "beta3": coefs[2],  # Term
                "beta4": coefs[3],  # Interaction
                "r2": score,
                "obs_count": len(day_data),
            }
            results.append(record)

        return pd.DataFrame(results).sort_values("date").reset_index(drop=True)

    @staticmethod
    def _print_stats(df: pd.DataFrame):
        print("\nSurface Factor Statistics (Bayesian):")
        print(df.describe()[["beta0", "beta1", "beta2", "beta3", "beta4", "r2"]])

        b2_mean = df["beta2"].mean()
        print(f"\nAverage Smile (Beta2): {b2_mean:.4f}")
