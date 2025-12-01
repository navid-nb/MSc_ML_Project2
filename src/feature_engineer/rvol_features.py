"""
Realized Volatility feature extraction for XGBoost hedging strategy.

This module extracts realized volatility features from high-frequency TAQ data.
It wraps the existing RealizedVolCalculator and adds trailing averages.

Features extracted:
- rvol: Daily realized volatility (annualized)
- rvol_21d: 21-day trailing average (monthly)
- rvol_63d: 63-day trailing average (quarterly)
- rvol_ratio: Ratio of short-term to long-term RVol (momentum signal)

Realized volatility is key because:
- High RVol → actual market turbulence → may need higher hedge
- RVol vs VIX gap → volatility risk premium signal
"""

import pandas as pd
import numpy as np
from src.features.realized import RealizedVolCalculator


class RVolFeatureExtractor:
    """
    Extracts realized volatility features for rebalancing dates.
    
    Can be initialized with:
    1. Pre-computed RVol DataFrame (from RealizedVolCalculator)
    2. Raw TAQ data (will compute RVol internally)
    """
    
    def __init__(self, rvol_df: pd.DataFrame = None, taq_df: pd.DataFrame = None):
        """
        Initialize with either pre-computed RVol or raw TAQ data.
        
        Args:
            rvol_df: Pre-computed DataFrame with columns: date, rvol
                    (from RealizedVolCalculator.run())
            taq_df: Raw TAQ 1-minute data (will compute RVol if rvol_df not provided)
        """
        if rvol_df is not None:
            self.daily_rvol = self._prepare_rvol(rvol_df)
        elif taq_df is not None:
            print("Computing realized volatility from TAQ data...")
            calculator = RealizedVolCalculator()
            raw_rvol = calculator.run(taq_df)
            self.daily_rvol = self._prepare_rvol(raw_rvol)
        else:
            raise ValueError("Must provide either rvol_df or taq_df")
    
    def _prepare_rvol(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and add trailing averages to RVol DataFrame."""
        df = df.copy()
        
        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])
        
        # Validate required columns
        if "rvol" not in df.columns:
            raise ValueError("RVol DataFrame must have 'rvol' column")
        
        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=["date"], keep="first")
        
        # Calculate trailing averages
        df["rvol_21d"] = df["rvol"].rolling(window=21, min_periods=1).mean()
        df["rvol_63d"] = df["rvol"].rolling(window=63, min_periods=1).mean()
        
        # Fill any leading NaNs with backfill (use next valid value)
        df["rvol_21d"] = df["rvol_21d"].bfill()
        df["rvol_63d"] = df["rvol_63d"].bfill()
        
        # Log transform RVol (reduces skewness, handles crisis spikes better)
        df["log_rvol"] = np.log(df["rvol"])
        df["log_rvol_21d"] = np.log(df["rvol_21d"])
        
        # Fill any NaN in log transforms
        df["log_rvol_21d"] = df["log_rvol_21d"].bfill()
        
        # Calculate momentum ratio (short-term / long-term)
        # Values > 1 indicate rising volatility
        df["rvol_ratio"] = df["rvol_21d"] / df["rvol_63d"]
        # Fill any remaining NaN (edge cases)
        df["rvol_ratio"] = df["rvol_ratio"].fillna(1.0)
        
        print(f"Prepared RVol data: {len(df)} days")
        print(f"Date range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
        
        return df
    
    def extract_features(
        self,
        rebalancing_dates: pd.DatetimeIndex,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Extract RVol features for rebalancing dates.
        
        Args:
            rebalancing_dates: DatetimeIndex of monthly rebalancing dates
            verbose: Whether to print summary
            
        Returns:
            DataFrame with RVol features for each rebalancing date
        """
        # Convert to list of timestamps for matching
        rebal_dates = pd.to_datetime(rebalancing_dates)
        
        # Define feature columns to extract (no change features - they cause leading NaNs)
        feature_cols = [
            "date", "rvol", "rvol_21d", "rvol_63d", 
            "log_rvol", "log_rvol_21d", "rvol_ratio"
        ]
        
        # Filter available columns
        available_cols = [c for c in feature_cols if c in self.daily_rvol.columns]
        
        # Filter to rebalancing dates
        rvol_features = self.daily_rvol[
            self.daily_rvol["date"].isin(rebal_dates)
        ][available_cols].copy()
        
        # Check for missing dates
        matched_dates = set(rvol_features["date"])
        missing_dates = [d for d in rebal_dates if d not in matched_dates]
        
        if missing_dates and verbose:
            print(f"Warning: {len(missing_dates)} rebalancing dates have no RVol data")
            print(f"  First missing: {missing_dates[0].strftime('%Y-%m-%d')}")
        
        # Sort by date
        rvol_features = rvol_features.sort_values("date").reset_index(drop=True)
        
        if verbose:
            self._print_summary(rvol_features, len(rebal_dates))
            print("\nFirst 5 rebalancing dates:")
            print(rvol_features.head().to_string(index=False))

        return rvol_features
    
    def _print_summary(self, rvol_features: pd.DataFrame, total_dates: int) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("REALIZED VOLATILITY FEATURE EXTRACTION")
        print("=" * 60)
        print(f"Rebalancing dates requested: {total_dates}")
        print(f"RVol features extracted: {len(rvol_features)}")
        print(f"Coverage: {100 * len(rvol_features) / total_dates:.1f}%")
        
        print(f"\nRVol statistics (annualized):")
        print(f"  Daily RVol:")
        print(f"    Mean: {rvol_features['rvol'].mean()*100:.1f}%")
        print(f"    Min: {rvol_features['rvol'].min()*100:.1f}%, Max: {rvol_features['rvol'].max()*100:.1f}%")
        
        if "rvol_21d" in rvol_features.columns:
            rvol_21d = rvol_features["rvol_21d"].dropna()
            print(f"  21-day Trailing RVol:")
            print(f"    Mean: {rvol_21d.mean()*100:.1f}%")
            print(f"    Min: {rvol_21d.min()*100:.1f}%, Max: {rvol_21d.max()*100:.1f}%")
    
    def validate(self, rvol_features: pd.DataFrame) -> dict:
        """
        Validate the extracted RVol features.
        
        Args:
            rvol_features: DataFrame from extract_features()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_rows": len(rvol_features),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing RVol values
        n_missing_rvol = rvol_features["rvol"].isna().sum()
        if n_missing_rvol > 0:
            results["issues"].append(f"RVol has {n_missing_rvol} missing values")
            results["is_valid"] = False
        
        # Check for duplicate dates
        n_duplicates = rvol_features.duplicated(subset=["date"]).sum()
        if n_duplicates > 0:
            results["issues"].append(f"Found {n_duplicates} duplicate dates")
            results["is_valid"] = False
        
        # Check for unreasonable RVol values (annualized)
        if (rvol_features["rvol"] < 0.01).any():
            results["issues"].append("RVol below 1% (unreasonably low)")
        if (rvol_features["rvol"] > 2.0).any():
            n_high = (rvol_features["rvol"] > 2.0).sum()
            results["issues"].append(f"RVol above 200% on {n_high} dates (check data)")
        
        # Check chronological order
        if not rvol_features["date"].is_monotonic_increasing:
            results["issues"].append("Dates are not in chronological order")

        validation = results
        print(f"Validation: {'   PASSED' if validation['is_valid'] else '✗ FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results
    
    def get_available_dates(self) -> pd.DatetimeIndex:
        """Return all dates with available RVol data."""
        return pd.DatetimeIndex(self.daily_rvol["date"])
    
    def get_feature_columns(self) -> list[str]:
        """Return the list of feature columns (excluding date)."""
        return ["rvol", "rvol_21d", "rvol_63d", "log_rvol", "log_rvol_21d", "rvol_ratio"]


def plot_rvol_features(rvol_features: pd.DataFrame, title: str = None) -> None:
    """
    Plot realized volatility features over time.
    
    Args:
        rvol_features: DataFrame from RVolFeatureExtractor.extract_features()
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    dates = pd.to_datetime(rvol_features["date"])
    
    # Plot 1: RVol Level with trailing averages
    ax1 = axes[0]
    ax1.plot(dates, rvol_features["rvol"] * 100, color="#2E86AB", 
             linewidth=1, alpha=0.5, label="Daily RVol")
    if "rvol_21d" in rvol_features.columns:
        ax1.plot(dates, rvol_features["rvol_21d"] * 100, color="#2E86AB", 
                 linewidth=2, label="21-day MA")
    if "rvol_63d" in rvol_features.columns:
        ax1.plot(dates, rvol_features["rvol_63d"] * 100, color="#A23B72", 
                 linewidth=2, label="63-day MA")
    ax1.axhline(y=20, color="orange", linestyle="--", alpha=0.7, label="20% (normal)")
    ax1.set_ylabel("RVol (%)")
    ax1.set_title("Realized Volatility at Rebalancing Dates")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: RVol Momentum Ratio
    ax2 = axes[1]
    if "rvol_ratio" in rvol_features.columns:
        ratio = rvol_features["rvol_ratio"]
        colors = ["red" if x > 1 else "green" for x in ratio]
        ax2.bar(dates, ratio, color=colors, alpha=0.7, width=20)
        ax2.axhline(y=1, color="black", linewidth=1, label="Ratio = 1")
        ax2.set_ylabel("21d / 63d Ratio")
        ax2.set_title("RVol Momentum (>1 = rising volatility)")
        ax2.grid(True, alpha=0.3)
    
    # Format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date")
    
    if title is None:
        title = f"Realized Volatility Features ({len(rvol_features)} periods)"
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.show()

