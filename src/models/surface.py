from typing import Any, Dict, cast

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import BayesianRidge, ElasticNet, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import SplineTransformer
from tqdm import tqdm


class IVSurfaceFeature(BaseEstimator, TransformerMixin):
    """Base class for transforming raw market data into a Design Matrix X."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        raise NotImplementedError


class PolynomialFactors(IVSurfaceFeature):
    """
    Polynomial Benchmark: Sigma ~ M + M^2 + T + M*T
    Simple, interpretable, but often too rigid for complex market smiles.
    """

    def transform(self, df):
        tau = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values
        M = np.log(K / F)
        X = np.column_stack([M, M**2, tau, M * tau])
        return np.nan_to_num(X)


class ParametricGoncalvesFactors(IVSurfaceFeature):
    def transform(self, df):
        T_CONV, T_MAX = 0.25, 1.5  # 550/365 ~ 1.5
        tau = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values

        # standardized moneyness
        M = np.log(F / K) / np.sqrt(tau)

        # factor 2: slope
        X2 = np.exp(-np.sqrt(tau / T_CONV))

        # factor 3: skew (bounded)
        X3 = np.where(M >= 0, M, np.tanh(M))

        # factor 4: smile
        term_log = np.log(tau / T_MAX)
        X4 = (1 - np.exp(-(M**2))) * term_log

        # factor 5: smirk (tail risk)
        X5 = np.zeros_like(M)
        mask_neg = M < 0
        if np.any(mask_neg):
            cubic_neg = (3 * M[mask_neg]) ** 3
            X5[mask_neg] = (1 - np.exp(cubic_neg)) * term_log[mask_neg]

        return np.nan_to_num(np.column_stack([X2, X3, X4, X5]))


class CubicSplineFactors(IVSurfaceFeature):
    """
    Non-Parametric B-Splines (Tensor Product).
    High flexibility, but prone to arbitrage (oscillations) if not regularized.
    """

    def __init__(self, n_knots=5):
        self.n_knots = n_knots
        self.spline_M = SplineTransformer(
            n_knots=n_knots, degree=3, include_bias=False, sparse_output=False
        )
        self.spline_T = SplineTransformer(
            n_knots=3, degree=2, include_bias=False, sparse_output=False
        )

    def fit(self, df, y=None):
        tau_raw = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values

        M_raw = np.log(F / K) / np.sqrt(tau_raw)

        self.spline_M.fit(M_raw.reshape(-1, 1))
        self.spline_T.fit(tau_raw.reshape(-1, 1))
        return self

    def transform(self, df):
        # 1. prepare inputs (1D)
        tau_raw = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values
        M_raw = np.log(F / K) / np.sqrt(tau_raw)

        # 2. get basis functions (dense arrays)
        # shape: (N_samples, n_features)
        X_M = self.spline_M.transform(M_raw.reshape(-1, 1))
        X_T = self.spline_T.transform(tau_raw.reshape(-1, 1))

        # 3. vectorized tensor product
        # we want every column of X_M multiplied by every column of X_T
        # broadcasting: (N, d1, 1) * (N, 1, d2) -> (N, d1, d2)
        interaction_3d = X_M[:, :, np.newaxis] * X_T[:, np.newaxis, :]

        # 4. flatten to design matrix (N, d1 * d2)
        X_combined = interaction_3d.reshape(X_M.shape[0], -1)

        return np.nan_to_num(X_combined)


class RobustSolverWrapper(BaseEstimator, RegressorMixin):
    """Wrapper to provide uniform interface and future error handling."""

    def __init__(self, solver):
        self.solver = solver

    def fit(self, X, y, sample_weight=None):
        self.solver.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.solver.predict(X)


class SolverFactory:
    @staticmethod
    def get_solver(name: str, params: Dict[str, Any]):
        if name == "ols":
            base = LinearRegression(fit_intercept=True)
        elif name == "ridge":
            base = Ridge(fit_intercept=True, random_state=42, **params)
        elif name == "elastic":
            base = ElasticNet(fit_intercept=True, random_state=42, **params)
        elif name == "bayesian":
            base = BayesianRidge(fit_intercept=True, **params)
        else:
            raise ValueError(f"Unknown solver: {name}")
        return RobustSolverWrapper(base)


def black_scholes_price(F, K, T, sigma, r, option_type="call"):
    """Standard Black-Scholes Price (Risk-Neutral)."""
    T = np.maximum(T, 1e-4)
    sigma = np.maximum(sigma, 1e-4)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    disc = np.exp(-r * T)
    if option_type == "call":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


class SurfaceEvaluator:
    @staticmethod
    def evaluate(df_fit: pd.DataFrame) -> Dict[str, float]:
        metrics = {}

        # Accuracy
        error = df_fit["model_iv"] - df_fit["impl_volatility"]
        metrics["rmse"] = np.sqrt(np.mean(error**2))

        # Physics
        metrics["arb_butterfly"] = SurfaceEvaluator._check_butterfly_strict(df_fit)
        metrics["arb_calendar"] = SurfaceEvaluator._check_calendar_strict(df_fit)
        return metrics

    @staticmethod
    def _check_butterfly_strict(df: pd.DataFrame) -> float:
        """Checks for negative probability density (Vertical Arbitrage)."""
        violations, total = 0, 0

        if "risk_free_rate" not in df.columns:
            df["risk_free_rate"] = 0.0

        for mat in df["days_to_maturity"].unique():
            sub = df[df["days_to_maturity"] == mat].sort_values("strike_price")
            if len(sub) < 5:
                continue

            K = sub["strike_price"].values
            r_val = sub["risk_free_rate"].values[0]

            prices = black_scholes_price(
                sub["market_forward_price"].values[0],
                K,
                mat / 365.0,
                sub["model_iv"].values,
                r=r_val,
                option_type="call",
            )

            # Discrete 2nd Derivative (Convexity)
            dK = np.diff(K)
            dC = np.diff(prices)
            slope = np.divide(dC, dK, out=np.zeros_like(dC), where=dK != 0)
            convexity = np.diff(slope)

            # Convexity must be positive (>= 0)
            violations += np.sum(convexity < -1e-6)
            total += len(convexity)
        return violations / total if total > 0 else 0

    @staticmethod
    def _check_calendar_strict(df: pd.DataFrame) -> float:
        """Checks for decreasing total variance (Time Arbitrage)."""
        violations, total = 0, 0
        m_col = "M_std" if "M_std" in df.columns else "impl_volatility"

        # Binning to compare similar moneyness across time
        df["M_bin"] = pd.cut(df[m_col], bins=10, labels=False)

        for b in df["M_bin"].unique():
            sub = df[df["M_bin"] == b].sort_values("days_to_maturity")
            if len(sub) < 2:
                continue

            # Total Variance = sigma^2 * T
            var = (sub["model_iv"] ** 2) * (sub["days_to_maturity"] / 365.0)

            # Variance should increase with time (no negative time value)
            diffs = np.diff(var)
            violations += np.sum(diffs < -1e-4)
            total += len(diffs)
        return violations / total if total > 0 else 0


class SurfaceGridSearch:
    def __init__(self, universe_df: pd.DataFrame):
        self.universe = universe_df
        self.results = []
        self.grid_config = self._generate_grid()

    @staticmethod
    def _generate_grid() -> list[dict]:
        configs = []

        alphas_param = np.logspace(-2, 1, 20)
        l1_fine = np.linspace(0.001, 0.005, 10)

        # 1.B: Ridge
        for a in alphas_param:
            for l1 in l1_fine:
                configs.append(
                    {
                        "name": f"Param_Elastic_a{a:.4f}_l1{l1:.3f}",
                        "feature": ParametricGoncalvesFactors(),
                        "solver": "elastic",
                        "params": {"alpha": a, "l1_ratio": l1, "max_iter": 3000},
                    }
                )

        # 1.B: Bayesian
        configs.append(
            {
                "name": "Param_Bayesian_Auto",
                "feature": ParametricGoncalvesFactors(),
                "solver": "bayesian",
                "params": {"max_iter": 500},
            }
        )

        # 2. cubic splines (high flexibility)
        knots_list = [3, 4, 5, 6]
        alphas_spline = np.logspace(-1, 2, 20)

        for k in knots_list:
            for a in alphas_spline:
                configs.append(
                    {
                        "name": f"Spline_k{k}_Ridge_a{a:.2f}",
                        "feature": CubicSplineFactors(n_knots=k),
                        "solver": "ridge",
                        "params": {"alpha": a},
                    }
                )

        # 3. polynomials (the benchmark)
        for a in [0.01, 1.0, 10.0]:
            configs.append(
                {
                    "name": f"Poly_Ridge_a{a}",
                    "feature": PolynomialFactors(),
                    "solver": "ridge",
                    "params": {"alpha": a},
                }
            )

        print(f"Generated {len(configs)} candidates.")
        return configs

    def run_tournament(self, n_test_dates=10) -> pd.DataFrame:
        print(
            f"\n{'=' * 80}\nINITIALIZING TOURNAMENT ({len(self.grid_config)} Candidates)\n{'=' * 80}"
        )
        all_dates = self.universe["date"].unique()
        np.random.seed(42)
        test_dates = np.random.choice(
            all_dates, size=min(n_test_dates, len(all_dates)), replace=False
        )
        evaluator = SurfaceEvaluator()

        # Use tqdm to track progress
        for config in tqdm(self.grid_config, desc="Tournament Progress"):
            model_name = config["name"]
            metrics_accum = []

            for date in test_dates:
                day_data = self.universe[self.universe["date"] == date].copy()
                if len(day_data) < 10:
                    continue

                tau = np.maximum(day_data["days_to_maturity"].values / 365.0, 1e-4)
                F = day_data["market_forward_price"].values
                K = day_data["strike_price"].values
                day_data["M_std"] = np.log(F / K) / np.sqrt(tau)

                train_df, test_df = train_test_split(
                    day_data, test_size=0.2, random_state=42
                )
                if len(train_df) < 5 or len(test_df) < 1:
                    continue

                feature_engine = cast(TransformerMixin, clone(config["feature"]))

                if hasattr(feature_engine, "fit"):
                    feature_engine.fit(train_df)

                X_train = feature_engine.transform(train_df)  # noqa
                X_test = feature_engine.transform(test_df)  # noqa
                y_train = train_df["impl_volatility"].values

                w_train = 1.0 / np.maximum(
                    (train_df["best_offer"] - train_df["best_bid"]).values, 0.01
                )

                solver = SolverFactory.get_solver(config["solver"], config["params"])
                solver.fit(X_train, y_train, sample_weight=w_train)

                test_df["model_iv"] = np.maximum(solver.predict(X_test), 1e-4)
                metrics_accum.append(evaluator.evaluate(test_df))

            if metrics_accum:
                avg_scores = pd.DataFrame(metrics_accum).mean().to_dict()
                avg_scores["Model"] = model_name
                self.results.append(avg_scores)

        return self._rank_results()

    def _rank_results(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame(self.results).set_index("Model")

        # If RMSE > 5% (0.05), the model is useless.
        valid_models = df[df["rmse"] < 0.05].copy()

        if valid_models.empty:
            print("[WARNING] All models exceeded 5% RMSE. Returning raw leaderboard.")
            valid_models = df.copy()

        # scoring
        valid_models["Score"] = (
            2.0 * valid_models["rmse"]
            + 5.0 * valid_models["arb_butterfly"]
            + 2.0 * valid_models["arb_calendar"]
        )
        return valid_models.sort_values("Score", ascending=True)


class OptimalSurfaceModeler:
    def __init__(self, config: Dict):
        self.config = config
        self.model = SolverFactory.get_solver(config["solver"], config["params"])
        self.feature_engine = config["feature"]

    def run(self, universe_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        print(f"\n{'=' * 60}\nRUNNING BEST MODEL CALIBRATION\n{'=' * 60}")

        stats_results = []
        params_results = []

        for date in tqdm(universe_df["date"].unique(), desc="Calibrating"):
            day_data = universe_df[universe_df["date"] == date].copy()
            if len(day_data) < 10:
                continue

            # clone and fit features
            best_engine = cast(TransformerMixin, clone(self.feature_engine))
            if hasattr(best_engine, "fit"):
                best_engine.fit(day_data)  # noqa

            X = best_engine.transform(day_data)  # noqa
            y = day_data["impl_volatility"].values
            w = 1.0 / np.maximum(
                (day_data["best_offer"] - day_data["best_bid"]).values, 0.01
            )

            # fit solver
            self.model.fit(X, y, sample_weight=w)

            # collect parameters
            raw_solver = self.model.solver
            params_record = {"date": date}

            # Beta 1 (intercept/level)
            params_record["beta_1"] = raw_solver.intercept_

            coefs = raw_solver.coef_
            if coefs.ndim > 1:
                coefs = coefs.flatten()

            for i, val in enumerate(coefs):
                params_record[f"beta_{i + 2}"] = val

            params_results.append(params_record)

            # collect statistics
            stats_record = {"date": date, "r2": raw_solver.score(X, y)}

            # add physics checks
            day_data["model_iv"] = self.model.predict(X)
            stats_record.update(SurfaceEvaluator.evaluate(day_data))

            stats_results.append(stats_record)

        return pd.DataFrame(stats_results), pd.DataFrame(params_results)


class BetaFeatureExtractor:
    """
    Extracts beta features for rebalancing dates from daily surface parameters.

    Can be initialized with:
    1. Pre-computed betas (from BetaCalibrator or surface.py)
    2. Or compute betas on-the-fly from universe data
    """

    # Human-readable labels for the Goncalves parametric betas
    BETA_LABELS = {
        "beta_1": "Level/Intercept",
        "beta_2": "Slope Decay",
        "beta_3": "Skew",
        "beta_4": "Smile",
        "beta_5": "Smirk/Tail",
    }

    def __init__(self, surface_model_params: pd.DataFrame):
        """
        Initialize with daily surface model parameters.

        Args:
            surface_model_params: DataFrame with columns: date, beta_1, beta_2, ...
                                 Can come from BetaCalibrator.calibrate() or
                                 OptimalSurfaceModeler.run()
        """
        self.daily_betas, self.beta_columns = self._prepare_betas(surface_model_params)

    @staticmethod
    def _prepare_betas(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Prepare and validate the beta DataFrame."""
        df = df.copy()

        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])

        # Dynamically detect beta columns (beta_1, beta_2, ..., beta_N)
        beta_cols = sorted(
            [col for col in df.columns if col.startswith("beta_")],
            key=lambda x: int(x.split("_")[1]),
        )

        if not beta_cols:
            raise ValueError("No beta columns found in surface_model_params")

        print(
            f"Detected {len(beta_cols)} beta columns: {beta_cols[0]} to {beta_cols[-1]}"
        )

        # Select only relevant columns
        cols_to_keep = ["date"] + beta_cols
        df = df[cols_to_keep].copy()

        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)

        # Remove duplicates (keep first if multiple per day)
        df = df.drop_duplicates(subset=["date"], keep="first")

        return df, beta_cols

    def extract_features(
        self,
        rebalancing_dates: pd.DatetimeIndex,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Extract beta features for rebalancing dates.

        Args:
            rebalancing_dates: DatetimeIndex of monthly rebalancing dates
            verbose: Whether to print summary

        Returns:
            DataFrame with columns: [date, beta_1, beta_2, beta_3, beta_4, beta_5]
        """
        # Convert to list of timestamps for matching
        rebal_dates = pd.to_datetime(rebalancing_dates)

        # Filter to rebalancing dates
        beta_features = self.daily_betas[
            self.daily_betas["date"].isin(rebal_dates)
        ].copy()

        # Check for missing dates
        matched_dates = set(beta_features["date"])
        missing_dates = [d for d in rebal_dates if d not in matched_dates]

        if missing_dates and verbose:
            print(f"Warning: {len(missing_dates)} rebalancing dates have no beta data")
            print(f"  First missing: {missing_dates[0].strftime('%Y-%m-%d')}")

        # Sort by date
        beta_features = beta_features.sort_values("date").reset_index(drop=True)

        if verbose:
            self._print_summary(beta_features, len(rebal_dates))
            print("\nFirst 5 extracted features from betas:")
            print(beta_features.head().to_string(index=False))

        return beta_features

    def _print_summary(self, beta_features: pd.DataFrame, total_dates: int) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("BETA FEATURE EXTRACTION")
        print("=" * 60)
        print(f"Rebalancing dates requested: {total_dates}")
        print(f"Beta features extracted: {len(beta_features)}")
        print(f"Coverage: {100 * len(beta_features) / total_dates:.1f}%")

        print(f"\nBeta statistics ({len(self.beta_columns)} features):")
        for col in self.beta_columns:
            values = beta_features[col]
            # Use label if available, otherwise just the column name
            label = self.BETA_LABELS.get(col, col)
            print(f"  {col} ({label}):")
            print(f"    Mean: {values.mean():.4f}, Std: {values.std():.4f}")
            print(f"    Min: {values.min():.4f}, Max: {values.max():.4f}")

    def validate(self, beta_features: pd.DataFrame) -> dict:
        """
        Validate the extracted beta features.

        Args:
            beta_features: DataFrame from extract_features()

        Returns:
            Dictionary with validation results
        """
        results = {
            "total_rows": len(beta_features),
            "n_beta_features": len(self.beta_columns),
            "is_valid": True,
            "issues": [],
        }

        # Check for missing values
        for col in self.beta_columns:
            n_missing = beta_features[col].isna().sum()
            if n_missing > 0:
                results["issues"].append(f"{col} has {n_missing} missing values")
                results["is_valid"] = False

        # Check for duplicate dates
        n_duplicates = beta_features.duplicated(subset=["date"]).sum()
        if n_duplicates > 0:
            results["issues"].append(f"Found {n_duplicates} duplicate dates")
            results["is_valid"] = False

        # Check for extreme values (potential data issues)
        for col in self.beta_columns:
            values = beta_features[col].dropna()
            if len(values) > 0:
                # Check for values more than 5 std from mean
                mean, std = values.mean(), values.std()
                if std > 0:  # Avoid division by zero
                    n_extreme = ((values - mean).abs() > 5 * std).sum()
                    if n_extreme > 0:
                        results["issues"].append(
                            f"{col} has {n_extreme} extreme values (>5 std from mean)"
                        )

        # Check chronological order
        if not beta_features["date"].is_monotonic_increasing:
            results["issues"].append("Dates are not in chronological order")

        validation = results
        print(f"\nValidation: {'  PASSED' if validation['is_valid'] else '  FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results

    def get_available_dates(self) -> pd.DatetimeIndex:
        """Return all dates with available beta data."""
        return pd.DatetimeIndex(self.daily_betas["date"])

    def get_beta_columns(self) -> list[str]:
        """Return the list of beta column names."""
        return self.beta_columns.copy()

    def get_n_features(self) -> int:
        """Return the number of beta features."""
        return len(self.beta_columns)


def get_best_model(
    universe_df: pd.DataFrame,
    search_engine: SurfaceGridSearch,
    leaderboard: pd.DataFrame,
    vetoed_model: None | str = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 50)
    print("FINAL LEADERBOARD")
    print("=" * 50)

    pd.options.display.float_format = "{:,.4f}".format
    print(leaderboard)

    winner_name = leaderboard.index[0]
    print(f"\n>>> TOURNAMENT WINNER: {winner_name} <<<")

    if vetoed_model:
        winner_name = vetoed_model
        print(f"\n>>> VETOED MODEL: {winner_name} <<<")

    winner_config = next(
        c for c in search_engine.grid_config if c["name"] == winner_name
    )

    best_model = OptimalSurfaceModeler(winner_config)
    stats_df, params_df = best_model.run(universe_df)

    return stats_df, params_df


def plot_parametric_betas(surface_model_params: pd.DataFrame) -> None:
    # prepare the data
    params_df = surface_model_params.copy()
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.sort_values("date")

    # get beta columns (beta_1 through beta_5)
    beta_cols = [col for col in params_df.columns if col.startswith("beta_")]

    # create the plot
    fig, axes = plt.subplots(len(beta_cols), 1, figsize=(14, 12), sharex=True)

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B"]
    labels = [
        "β₁ (Long-term ATM IV)",
        "β₂ (Time to maturity slope)",
        "β₃ (Moneyness slope)",
        "β₄ (Smile attenuation)",
        "β₅ (Smirk)",
    ]

    for i, (col, ax) in enumerate(zip(beta_cols, axes)):
        ax.plot(
            params_df["date"], params_df[col], color=colors[i], linewidth=0.8, alpha=0.7
        )

        # add rolling mean for trend visibility
        rolling_mean = params_df[col].rolling(window=21, min_periods=1).mean()
        ax.plot(
            params_df["date"],
            rolling_mean,
            color=colors[i],
            linewidth=2,
            label=f"{labels[i]} (21-day MA)",
        )

        ax.set_ylabel(labels[i], fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.axhline(y=0, color="black", linestyle="--", linewidth=0.5, alpha=0.5)

    # format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=11)

    fig.suptitle(
        "Evolution of Implied Volatility Surface Parameters (2007-2024)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.data.coverage import Coverage
    from src.data.pipeline import DataPipeline
    from src.features.universe import UniverseSelector

    np.random.seed(42)

    # 1. load Data
    raw_data = DataPipeline().run(
        ticker="SPY", start_date="2019-01-01", end_date="2019-03-01", mode="last"
    )

    # 2. clean data
    cleaned_dict = Coverage().run(raw_data)

    # 3. universe selection
    _universe_df = UniverseSelector().run(cleaned_dict)

    # 4. tournament
    _search_engine = SurfaceGridSearch(_universe_df)
    _leaderboard = _search_engine.run_tournament(n_test_dates=5)

    # 5. run
    stats, betas = get_best_model(_universe_df, _search_engine, _leaderboard)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
