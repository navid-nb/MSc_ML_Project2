"""
Feature matrix assembly for XGBoost hedging strategy.

This module merges all individual feature sets into a single training-ready
DataFrame with features (X) and target (y).

Features included:
- Beta features (Task 3.1): β₁-β₅ IV surface parameters
- VIX features (Task 3.2): VIX level and momentum
- RVol features (Task 3.3): Realized volatility and trailing averages
- Contract features (Task 3.4): Moneyness and days to maturity

Target:
- w_opt: Optimal hedge weight from Task 2.4
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional


class FeatureMatrixAssembler:
    """
    Assembles all features and target into a single training DataFrame.
    
    This class merges:
    - beta_features (from BetaFeatureExtractor)
    - vix_features (from VIXFeatureExtractor)
    - rvol_features (from RVolFeatureExtractor)
    - contract_features (from ContractFeatureExtractor)
    - target_df (from TargetCalculator)
    """
    
    # Default feature columns for XGBoost
    # Note: Excludes change features (vix_change_*, rvol_change_*) to avoid leading NaNs
    DEFAULT_FEATURE_COLS = [
        # Beta features (IV surface shape) - can be negative, no log
        "beta_1", "beta_2", "beta_3", "beta_4", "beta_5",
        # VIX features (implied vol expectation) - use log for level
        "log_vix", "vix_std_21d", "vix_zscore",
        # RVol features (realized vol) - use log for levels
        "log_rvol", "log_rvol_21d", "rvol_ratio",
        # Contract features - log_moneyness already exists
        "log_moneyness", "days_to_maturity",
    ]
    
    TARGET_COL = "w_opt"
    
    def __init__(self):
        """Initialize the assembler."""
        self.training_df = None
        self.feature_cols = None
        self.available_features = None
    
    def assemble(
        self,
        beta_features: pd.DataFrame,
        vix_features: pd.DataFrame,
        rvol_features: pd.DataFrame,
        contract_features: pd.DataFrame,
        target_df: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Assemble all features and target into a single DataFrame.
        
        Args:
            beta_features: DataFrame from BetaFeatureExtractor
            vix_features: DataFrame from VIXFeatureExtractor
            rvol_features: DataFrame from RVolFeatureExtractor
            contract_features: DataFrame from ContractFeatureExtractor
            target_df: DataFrame from TargetCalculator (must have 'date' and 'w_opt')
            verbose: Whether to print summary
            
        Returns:
            Complete training DataFrame
        """
        if verbose:
            print(f"\n{'=' * 60}")
            print("ASSEMBLING FEATURE MATRIX")
            print("=" * 60)
        
        # Ensure all date columns are datetime
        for df in [beta_features, vix_features, rvol_features, contract_features, target_df]:
            df["date"] = pd.to_datetime(df["date"])
        
        # Start with beta features
        merged = beta_features.copy()
        if verbose:
            print(f"Starting with beta features: {len(merged)} rows")
        
        # Merge VIX features
        merged = merged.merge(vix_features, on="date", how="inner")
        if verbose:
            print(f"After VIX merge: {len(merged)} rows")
        
        # Merge RVol features
        merged = merged.merge(rvol_features, on="date", how="inner")
        if verbose:
            print(f"After RVol merge: {len(merged)} rows")
        
        # Merge contract features
        merged = merged.merge(contract_features, on="date", how="inner")
        if verbose:
            print(f"After contract merge: {len(merged)} rows")
        
        # Merge target
        target_cols = ["date", self.TARGET_COL]
        if self.TARGET_COL not in target_df.columns:
            raise ValueError(f"Target column '{self.TARGET_COL}' not found in target_df")
        
        # Also include spy_return if available (useful for analysis)
        if "spy_return" in target_df.columns:
            target_cols.append("spy_return")
        
        merged = merged.merge(target_df[target_cols], on="date", how="inner")
        if verbose:
            print(f"After target merge: {len(merged)} rows")
        
        # Sort by date
        merged = merged.sort_values("date").reset_index(drop=True)
        
        # Store results
        self.training_df = merged
        self.available_features = [c for c in merged.columns if c not in ["date", self.TARGET_COL, "spy_return"]]
        self.feature_cols = [c for c in self.DEFAULT_FEATURE_COLS if c in self.available_features]
        
        if verbose:
            self._print_summary()
            print(f"\n{'=' * 60}")
            print("TRAINING DATA SAMPLE")
            print("=" * 60)
            print(f"\nSelected features: {self.get_feature_cols()}")
            print(f"\nFirst 5 rows:")
            print(self.training_df.head())

            print(f"\nLast 5 rows:")
            print(self.training_df.tail())
        
        return merged
    
    def _print_summary(self) -> None:
        """Print summary of assembled data."""
        print(f"\n{'=' * 60}")
        print("FEATURE MATRIX SUMMARY")
        print("=" * 60)
        print(f"Total samples: {len(self.training_df)}")
        print(f"Date range: {self.training_df['date'].min().strftime('%Y-%m-%d')} to {self.training_df['date'].max().strftime('%Y-%m-%d')}")
        
        print(f"\nAvailable features: {len(self.available_features)}")
        print(f"Selected features: {len(self.feature_cols)}")
        
        print(f"\nFeature columns:")
        for col in self.feature_cols:
            values = self.training_df[col]
            n_missing = values.isna().sum()
            print(f"  {col}: mean={values.mean():.4f}, std={values.std():.4f}, missing={n_missing}")
        
        print(f"\nTarget column: {self.TARGET_COL}")
        target = self.training_df[self.TARGET_COL]
        print(f"  Mean: {target.mean()*100:.2f}%")
        print(f"  Min: {target.min()*100:.2f}%, Max: {target.max()*100:.2f}%")
    
    def get_X_y(self, feature_cols: List[str] = None) -> tuple:
        """
        Get feature matrix X and target vector y.
        
        Args:
            feature_cols: Optional list of feature columns to use.
                         If None, uses default feature columns.
            
        Returns:
            Tuple of (X, y) as numpy arrays
        """
        if self.training_df is None:
            raise ValueError("Must call assemble() first")
        
        if feature_cols is None:
            feature_cols = self.feature_cols
        
        # Check all columns exist
        missing = [c for c in feature_cols if c not in self.training_df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        X = self.training_df[feature_cols].values
        y = self.training_df[self.TARGET_COL].values
        
        return X, y
    
    def get_train_test_split(
        self, 
        train_end: str, 
        test_start: str = None,
        test_end: str = None,
        feature_cols: List[str] = None
    ) -> Dict:
        """
        Get train/test split based on dates.
        
        Args:
            train_end: End date for training data (inclusive)
            test_start: Start date for test data (default: day after train_end)
            test_end: End date for test data (default: end of data)
            feature_cols: Optional list of feature columns
            
        Returns:
            Dictionary with X_train, y_train, X_test, y_test, dates_train, dates_test
        """
        if self.training_df is None:
            raise ValueError("Must call assemble() first")
        
        if feature_cols is None:
            feature_cols = self.feature_cols
        
        train_end = pd.to_datetime(train_end)
        
        if test_start is None:
            test_start = train_end + pd.Timedelta(days=1)
        else:
            test_start = pd.to_datetime(test_start)
        
        # Split data
        train_mask = self.training_df["date"] <= train_end
        test_mask = self.training_df["date"] >= test_start
        
        if test_end is not None:
            test_end = pd.to_datetime(test_end)
            test_mask = test_mask & (self.training_df["date"] <= test_end)
        
        train_df = self.training_df[train_mask]
        test_df = self.training_df[test_mask]
        
        return {
            "X_train": train_df[feature_cols].values,
            "y_train": train_df[self.TARGET_COL].values,
            "X_test": test_df[feature_cols].values,
            "y_test": test_df[self.TARGET_COL].values,
            "dates_train": train_df["date"].values,
            "dates_test": test_df["date"].values,
            "n_train": len(train_df),
            "n_test": len(test_df),
        }
    
    def validate(self) -> dict:
        """
        Validate the assembled feature matrix.
        
        Returns:
            Dictionary with validation results
        """
        if self.training_df is None:
            raise ValueError("Must call assemble() first")
        
        results = {
            "total_rows": len(self.training_df),
            "n_features": len(self.feature_cols),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing values in features
        for col in self.feature_cols:
            n_missing = self.training_df[col].isna().sum()
            if n_missing > 0:
                results["issues"].append(f"{col} has {n_missing} missing values")
                results["is_valid"] = False
        
        # Check for missing target values
        n_missing_target = self.training_df[self.TARGET_COL].isna().sum()
        if n_missing_target > 0:
            results["issues"].append(f"Target has {n_missing_target} missing values")
            results["is_valid"] = False
        
        # Check for duplicate dates
        n_duplicates = self.training_df.duplicated(subset=["date"]).sum()
        if n_duplicates > 0:
            results["issues"].append(f"Found {n_duplicates} duplicate dates")
            results["is_valid"] = False
        
        # Check target range
        target = self.training_df[self.TARGET_COL]
        if (target < 0).any():
            results["issues"].append("Target has negative values")
            results["is_valid"] = False
        if (target > 0.15).any():
            n_high = (target > 0.15).sum()
            results["issues"].append(f"Target > 15% on {n_high} dates (may be extreme)")
        
        # Check chronological order
        if not self.training_df["date"].is_monotonic_increasing:
            results["issues"].append("Dates are not in chronological order")
        
        # Check expected row count (~180 for 15 years of monthly data)
        if len(self.training_df) < 100:
            results["issues"].append(f"Only {len(self.training_df)} samples (expected ~180)")

        validation = results
        print(f"Validation: {'  PASSED' if validation['is_valid'] else '  FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results
    
    def save(self, filepath: str) -> None:
        """Save the training data to parquet file."""
        if self.training_df is None:
            raise ValueError("Must call assemble() first")
        
        self.training_df.to_parquet(filepath, index=False)
        print(f"Saved training data to {filepath}")
    
    def get_feature_cols(self) -> List[str]:
        """Return the list of selected feature columns."""
        return self.feature_cols.copy() if self.feature_cols else []
    
    def get_all_available_features(self) -> List[str]:
        """Return all available feature columns."""
        return self.available_features.copy() if self.available_features else []


def plot_feature_distributions(training_df: pd.DataFrame, feature_cols: List[str] = None) -> None:
    """
    Plot histograms of all features.
    
    Args:
        training_df: DataFrame from FeatureMatrixAssembler.assemble()
        feature_cols: Optional list of features to plot
    """
    import matplotlib.pyplot as plt
    
    if feature_cols is None:
        feature_cols = [c for c in training_df.columns 
                       if c not in ["date", "w_opt", "spy_return"]]
    
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
    axes = axes.flatten()
    
    for i, col in enumerate(feature_cols):
        ax = axes[i]
        data = training_df[col].dropna()
        ax.hist(data, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.3f}')
        ax.set_title(col, fontsize=10)
        ax.set_xlabel('')
        ax.legend(fontsize=8)
    
    # Hide empty subplots
    for i in range(len(feature_cols), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Feature Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_feature_correlations(training_df: pd.DataFrame, feature_cols: List[str] = None) -> None:
    """
    Plot correlation matrix of features.
    
    Args:
        training_df: DataFrame from FeatureMatrixAssembler.assemble()
        feature_cols: Optional list of features to include
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    if feature_cols is None:
        feature_cols = [c for c in training_df.columns 
                       if c not in ["date", "spy_return"]]
    
    # Compute correlation matrix
    corr_matrix = training_df[feature_cols].corr()
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt='.2f', 
        cmap='RdBu_r', 
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax
    )
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

