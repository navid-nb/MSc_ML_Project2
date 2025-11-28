"""
Beta feature extraction for XGBoost hedging strategy.

This module contains all functionality for computing and extracting IV surface betas:
1. ParametricGoncalvesFactors - transforms option data into design matrix
2. BetaCalibrator - calibrates betas daily using pure Ridge regression
3. BetaFeatureExtractor - extracts betas for rebalancing dates

The betas capture the shape of the volatility surface:
- β₁: Level/Intercept (overall IV level) - from model intercept
- β₂: Slope Decay - exp(-sqrt(tau/T_CONV)) captures term structure
- β₃: Skew - bounded moneyness effect (put/call asymmetry)
- β₄: Smile - curvature effect (1 - exp(-M²)) * log(tau/T_MAX)
- β₅: Smirk/Tail - deep OTM put behavior (tail risk)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, TransformerMixin
from tqdm import tqdm


# =============================================================================
# FEATURE TRANSFORMER (from surface.py)
# =============================================================================

class ParametricGoncalvesFactors(BaseEstimator, TransformerMixin):
    """
    Parametric Goncalves (2021) factors for IV surface modeling.
    
    Transforms option data (moneyness, time-to-maturity) into a design matrix
    with 4 interpretable factors capturing different aspects of the smile/skew.
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform option data into design matrix.
        
        Args:
            df: DataFrame with columns: days_to_maturity, market_forward_price, strike_price
            
        Returns:
            Design matrix with 4 columns (X2, X3, X4, X5)
        """
        T_CONV, T_MAX = 0.25, 3.0
        tau = np.maximum(df["days_to_maturity"].values / 365.0, 1e-4)
        F = df["market_forward_price"].values
        K = df["strike_price"].values

        # Standardized moneyness
        M = np.log(F / K) / np.sqrt(tau)

        # Factor 2: Slope decay (term structure)
        X2 = np.exp(-np.sqrt(tau / T_CONV))

        # Factor 3: Skew (bounded moneyness)
        X3 = np.where(M >= 0, M, np.tanh(M))

        # Factor 4: Smile (curvature)
        term_log = np.log(tau / T_MAX)
        X4 = (1 - np.exp(-(M**2))) * term_log

        # Factor 5: Smirk (tail risk for OTM puts)
        X5 = np.zeros_like(M)
        mask_neg = M < 0
        if np.any(mask_neg):
            cubic_neg = (3 * M[mask_neg]) ** 3
            X5[mask_neg] = (1 - np.exp(cubic_neg)) * term_log[mask_neg]

        return np.nan_to_num(np.column_stack([X2, X3, X4, X5]))


# =============================================================================
# BETA CALIBRATOR (Pure Ridge, no L1/Lasso)
# =============================================================================

class BetaCalibrator:
    """
    Calibrates IV surface betas using pure Ridge regression (L2 only).
    
    Unlike ElasticNet, Ridge regression will NEVER shrink coefficients to zero,
    which is appropriate when we have only 5 interpretable parameters.
    
    Args:
        alpha: Ridge regularization strength (default: 1.0)
    """
    
    # Beta labels for interpretation
    BETA_LABELS = [
        "β₁ (Level/Intercept)",
        "β₂ (Slope Decay)",
        "β₃ (Skew)",
        "β₄ (Smile)",
        "β₅ (Smirk/Tail)",
    ]
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.feature_transformer = ParametricGoncalvesFactors()
        self.model = Ridge(alpha=alpha, fit_intercept=True)
    
    def calibrate(self, universe_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
        """
        Calibrate betas for each trading day in the universe.
        
        Args:
            universe_df: Option universe DataFrame with columns:
                         date, days_to_maturity, market_forward_price, 
                         strike_price, impl_volatility, best_bid, best_offer
            verbose: Whether to show progress bar
            
        Returns:
            DataFrame with columns: date, beta_1, beta_2, beta_3, beta_4, beta_5
        """
        if verbose:
            print(f"\n{'=' * 60}")
            print("CALIBRATING IV SURFACE BETAS (Pure Ridge)")
            print("=" * 60)
            print(f"Regularization alpha: {self.alpha}")
        
        params_results = []
        dates = universe_df["date"].unique()
        
        iterator = tqdm(dates, desc="Calibrating") if verbose else dates
        
        for date in iterator:
            day_data = universe_df[universe_df["date"] == date].copy()
            
            # Skip if insufficient data
            if len(day_data) < 10:
                continue
            
            # Transform features
            X = self.feature_transformer.transform(day_data)
            y = day_data["impl_volatility"].values
            
            # Sample weights (inverse bid-ask spread)
            w = 1.0 / np.maximum(
                (day_data["best_offer"] - day_data["best_bid"]).values, 0.01
            )
            
            # Fit Ridge model
            self.model.fit(X, y, sample_weight=w)
            
            # Collect betas
            params_record = {"date": date}
            params_record["beta_1"] = self.model.intercept_  # Intercept = level
            
            coefs = self.model.coef_
            if coefs.ndim > 1:
                coefs = coefs.flatten()
            
            for i, val in enumerate(coefs):
                params_record[f"beta_{i + 2}"] = val
            
            params_results.append(params_record)
        
        result_df = pd.DataFrame(params_results)
        
        if verbose:
            print(f"\nCalibrated {len(result_df)} days")
            print(f"Date range: {result_df['date'].min()} to {result_df['date'].max()}")
        
        return result_df
    
    def find_best_alpha(
        self, 
        universe_df: pd.DataFrame, 
        alphas: list = None,
        n_test_dates: int = 10,
        verbose: bool = True
    ) -> tuple[float, pd.DataFrame]:
        """
        Find the best Ridge alpha using cross-validation on a subset of dates.
        
        Args:
            universe_df: Option universe DataFrame
            alphas: List of alpha values to test (default: logspace from 0.01 to 100)
            n_test_dates: Number of random dates to test on
            verbose: Whether to print progress
            
        Returns:
            Tuple of (best_alpha, results_df)
        """
        if alphas is None:
            alphas = np.logspace(-2, 2, 20)
        
        if verbose:
            print(f"\n{'=' * 60}")
            print("FINDING BEST RIDGE ALPHA")
            print("=" * 60)
            print(f"Testing {len(alphas)} alpha values on {n_test_dates} dates")
        
        # Sample random test dates
        np.random.seed(42)
        all_dates = universe_df["date"].unique()
        test_dates = np.random.choice(
            all_dates, size=min(n_test_dates, len(all_dates)), replace=False
        )
        
        results = []
        
        for alpha in tqdm(alphas, desc="Testing alphas") if verbose else alphas:
            rmse_list = []
            
            for date in test_dates:
                day_data = universe_df[universe_df["date"] == date].copy()
                if len(day_data) < 20:
                    continue
                
                # Train/test split
                n_train = int(len(day_data) * 0.8)
                train_data = day_data.iloc[:n_train]
                test_data = day_data.iloc[n_train:]
                
                # Fit on train
                X_train = self.feature_transformer.transform(train_data)
                y_train = train_data["impl_volatility"].values
                
                model = Ridge(alpha=alpha, fit_intercept=True)
                model.fit(X_train, y_train)
                
                # Evaluate on test
                X_test = self.feature_transformer.transform(test_data)
                y_test = test_data["impl_volatility"].values
                y_pred = model.predict(X_test)
                
                rmse = np.sqrt(np.mean((y_pred - y_test) ** 2))
                rmse_list.append(rmse)
            
            if rmse_list:
                results.append({
                    "alpha": alpha,
                    "mean_rmse": np.mean(rmse_list),
                    "std_rmse": np.std(rmse_list)
                })
        
        results_df = pd.DataFrame(results).sort_values("mean_rmse")
        best_alpha = results_df.iloc[0]["alpha"]
        
        if verbose:
            print(f"\nBest alpha: {best_alpha:.4f}")
            print(f"Best RMSE: {results_df.iloc[0]['mean_rmse']:.4f}")
            print("\nTop 5 alphas:")
            print(results_df.head().to_string(index=False))
        
        # Update internal alpha
        self.alpha = best_alpha
        self.model = Ridge(alpha=best_alpha, fit_intercept=True)
        
        return best_alpha, results_df


# =============================================================================
# BETA FEATURE EXTRACTOR (for XGBoost)
# =============================================================================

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
    
    def _prepare_betas(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Prepare and validate the beta DataFrame."""
        df = df.copy()
        
        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])
        
        # Dynamically detect beta columns (beta_1, beta_2, ..., beta_N)
        beta_cols = sorted(
            [col for col in df.columns if col.startswith("beta_")],
            key=lambda x: int(x.split("_")[1])
        )
        
        if not beta_cols:
            raise ValueError("No beta columns found in surface_model_params")
        
        print(f"Detected {len(beta_cols)} beta columns: {beta_cols[0]} to {beta_cols[-1]}")
        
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


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_betas(surface_model_params: pd.DataFrame, title: str = None) -> None:
    """
    Plot the evolution of IV surface betas over time.
    
    Args:
        surface_model_params: DataFrame with columns: date, beta_1, ..., beta_5
        title: Optional custom title
    """
    # Prepare the data
    params_df = surface_model_params.copy()
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.sort_values("date")

    # Get beta columns (beta_1 through beta_5)
    beta_cols = [col for col in params_df.columns if col.startswith("beta_")]
    beta_cols = sorted(beta_cols, key=lambda x: int(x.split("_")[1]))

    # Create the plot
    fig, axes = plt.subplots(len(beta_cols), 1, figsize=(14, 12), sharex=True)

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B"]
    labels = [
        "β₁ (Level/Intercept)",
        "β₂ (Slope Decay)",
        "β₃ (Skew)",
        "β₄ (Smile)",
        "β₅ (Smirk/Tail)",
    ]

    for i, (col, ax) in enumerate(zip(beta_cols, axes)):
        ax.plot(
            params_df["date"], params_df[col], 
            color=colors[i], linewidth=0.8, alpha=0.5
        )

        # Add rolling mean for trend visibility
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

    # Format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=11)

    if title is None:
        title = f"Daily Evolution of IV Surface Betas ({len(params_df)} days)"
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.show()
