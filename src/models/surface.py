from typing import Any, Dict, cast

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
    """
    5-Factor Parametric Model (Goncalves & Guidolin).
    Uses financial physics (decay, bounded skew) to constrain the surface.
    """

    def transform(self, df):
        T_CONV, T_MAX = 0.25, 3.0
        tau = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values

        M = np.log(F / K) / np.sqrt(tau)

        X2 = np.exp(-np.sqrt(tau / T_CONV))
        X3 = np.where(M >= 0, M, np.tanh(M))
        term_log = np.log(tau / T_MAX)
        X4 = (1 - np.exp(-(M**2))) * term_log
        cubic = (3 * M) ** 3
        X5 = np.where(M < 0, (1 - np.exp(cubic)) * term_log, 0.0)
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
        # 1. Prepare Inputs (1D)
        tau_raw = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values
        M_raw = np.log(F / K) / np.sqrt(tau_raw)

        # 2. Get Basis Functions (Dense Arrays)
        # Shape: (N_samples, n_features)
        X_M = self.spline_M.transform(M_raw.reshape(-1, 1))
        X_T = self.spline_T.transform(tau_raw.reshape(-1, 1))

        # 3. Vectorized Tensor Product (Interaction)
        # We want every column of X_M multiplied by every column of X_T
        # Broadcasting: (N, d1, 1) * (N, 1, d2) -> (N, d1, d2)
        interaction_3d = X_M[:, :, np.newaxis] * X_T[:, np.newaxis, :]

        # 4. Flatten to Design Matrix (N, d1 * d2)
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
            base = Ridge(fit_intercept=True, **params)
        elif name == "elastic":
            base = ElasticNet(fit_intercept=True, **params)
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
        """Generates a combinatorial grid of hypotheses to test."""
        configs = []

        # 1. Polynomials (Baseline)
        for alpha in [0.0, 0.1, 1.0]:
            name = "Poly_OLS" if alpha == 0.0 else f"Poly_Ridge_a{alpha}"
            solver = "ols" if alpha == 0.0 else "ridge"
            configs.append(
                {
                    "name": name,
                    "feature": PolynomialFactors(),
                    "solver": solver,
                    "params": {"alpha": alpha} if alpha > 0 else {},
                }
            )

        # 2. Parametric (5-Factor)
        alphas = [0.001, 0.01]
        l1_ratios = [0.1, 0.5, 0.9]
        for alpha in alphas:
            for l1 in l1_ratios:
                configs.append(
                    {
                        "name": f"Param_Elastic_a{alpha}_l1{l1}",
                        "feature": ParametricGoncalvesFactors(),
                        "solver": "elastic",
                        "params": {"alpha": alpha, "l1_ratio": l1},
                    }
                )

        # 3. Splines
        knots = [3, 4, 5, 6]
        spline_alphas = [0.1, 1.0, 10.0]
        for k in knots:
            for a in spline_alphas:
                configs.append(
                    {
                        "name": f"Spline_k{k}_Ridge_a{a}",
                        "feature": CubicSplineFactors(n_knots=k),
                        "solver": "ridge",
                        "params": {"alpha": a},
                    }
                )

        return configs

    def run_tournament(self, n_test_dates=10) -> pd.DataFrame:
        print(
            f"\n{'=' * 80}\nINITIALIZING TOURNAMENT ({len(self.grid_config)} Candidates)\n{'=' * 80}"
        )
        all_dates = self.universe["date"].unique()
        test_dates = np.random.choice(
            all_dates, size=min(n_test_dates, len(all_dates)), replace=False
        )
        evaluator = SurfaceEvaluator()

        for config in self.grid_config:
            model_name = config["name"]
            metrics_accum = []

            for date in test_dates:
                day_data = self.universe[self.universe["date"] == date].copy()
                if len(day_data) < 10:
                    continue

                # Prepare Standardized Moneyness for Modeling
                tau = np.maximum(day_data["days_to_maturity"].values / 365.0, 1e-4)
                F = day_data["market_forward_price"].values
                K = day_data["strike_price"].values
                day_data["M_std"] = np.log(F / K) / np.sqrt(tau)

                train_df, test_df = train_test_split(
                    day_data, test_size=0.2, random_state=42
                )
                if len(train_df) < 5 or len(test_df) < 1:
                    continue

                # Clone to prevent state leakage
                feature_engine = cast(TransformerMixin, clone(config["feature"]))

                feature_engine.fit(train_df)  # noqa

                X_train = feature_engine.transform(train_df)  # noqa
                X_test = feature_engine.transform(test_df)  # noqa
                y_train = train_df["impl_volatility"].values

                # Weight by liquidity (inverse spread)
                w_train = 1.0 / np.maximum(
                    (train_df["best_offer"] - train_df["best_bid"]).values, 0.01
                )

                solver = SolverFactory.get_solver(config["solver"], config["params"])
                solver.fit(X_train, y_train, sample_weight=w_train)

                # Enforce floor
                test_df["model_iv"] = np.maximum(solver.predict(X_test), 1e-4)
                metrics_accum.append(evaluator.evaluate(test_df))

            avg_scores = pd.DataFrame(metrics_accum).mean().to_dict()
            avg_scores["Model"] = model_name
            self.results.append(avg_scores)

        return self._rank_results()

    def _rank_results(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame(self.results).set_index("Model")

        # Weighted Score: Penalize Physics violations heavily
        df["Score"] = (
            1.0 * df["rmse"] + 5.0 * df["arb_butterfly"] + 2.0 * df["arb_calendar"]
        )
        return df.sort_values("Score", ascending=True)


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


def get_best_model(
    universe_df: pd.DataFrame,
    search_engine: SurfaceGridSearch,
    leaderboard: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 50)
    print("FINAL LEADERBOARD")
    print("=" * 50)

    pd.options.display.float_format = "{:,.4f}".format
    print(leaderboard)

    winner_name = leaderboard.index[0]
    print(f"\n>>> TOURNAMENT WINNER: {winner_name} <<<")

    winner_config = next(
        c for c in search_engine.grid_config if c["name"] == winner_name
    )

    best_model = OptimalSurfaceModeler(winner_config)
    stats_df, params_df = best_model.run(universe_df)

    return stats_df, params_df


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
