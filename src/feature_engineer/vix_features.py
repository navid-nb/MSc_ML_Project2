"""
VIX feature extraction for XGBoost hedging strategy.

This module extracts VIX-related features for the hedging model:
- VIX level (market's 30-day forward volatility expectation)
- VIX momentum (changes over various horizons)
- VIX range (intraday volatility of volatility)

VIX is a key feature because:
- High VIX → market stress → higher optimal hedge weight
- VIX momentum → regime changes → adjustment signals
"""

import pandas as pd
import numpy as np


class VIXFeatureExtractor:
    """
    Extracts VIX features for rebalancing dates.
    
    The VIX (CBOE Volatility Index) measures the market's expectation of 
    30-day forward volatility implied from S&P 500 options.
    
    Features extracted:
    - vix: VIX close level
    - vix_change_1d: 1-day percentage change
    - vix_change_5d: 5-day percentage change (weekly momentum)
    - vix_change_21d: 21-day percentage change (monthly momentum)
    - vix_range: Intraday range (high - low) / close
    """
    
    def __init__(self, vix_df: pd.DataFrame):
        """
        Initialize with VIX data from the data pipeline.
        
        Args:
            vix_df: DataFrame from clean_data['vix']
                   Must have columns: date, vix
                   Optional columns: vixh, vixl (for range feature)
        """
        self.daily_vix = self._prepare_vix(vix_df)
    
    def _prepare_vix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and validate the VIX DataFrame."""
        df = df.copy()
        
        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])
        
        # Validate required columns
        if "vix" not in df.columns:
            raise ValueError("VIX DataFrame must have 'vix' column")
        
        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)
        
        # Remove duplicates (keep first if multiple per day)
        df = df.drop_duplicates(subset=["date"], keep="first")
        
        # Log transform VIX (reduces skewness, handles crisis spikes better)
        df["log_vix"] = np.log(df["vix"])
        
        # Calculate VIX level relative to its rolling mean (z-score)
        df["vix_ma_21d"] = df["vix"].rolling(window=21, min_periods=1).mean()
        df["vix_std_21d"] = df["vix"].rolling(window=21, min_periods=2).std()
        
        # Fill leading NaN in vix_std_21d with next valid value (backfill)
        df["vix_std_21d"] = df["vix_std_21d"].bfill()
        
        df["vix_zscore"] = (df["vix"] - df["vix_ma_21d"]) / df["vix_std_21d"]
        
        # Handle any remaining edge cases
        df["vix_zscore"] = df["vix_zscore"].fillna(0)
        
        # Calculate intraday range if high/low available
        if "vixh" in df.columns and "vixl" in df.columns:
            df["vix_range"] = (df["vixh"] - df["vixl"]) / df["vix"]
        else:
            df["vix_range"] = np.nan
        
        print(f"Prepared VIX data: {len(df)} days")
        print(f"Date range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
        
        return df
    
    def extract_features(
        self,
        rebalancing_dates: pd.DatetimeIndex,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Extract VIX features for rebalancing dates.
        
        Args:
            rebalancing_dates: DatetimeIndex of monthly rebalancing dates
            verbose: Whether to print summary
            
        Returns:
            DataFrame with VIX features for each rebalancing date
        """
        # Convert to list of timestamps for matching
        rebal_dates = pd.to_datetime(rebalancing_dates)
        
        # Define feature columns to extract (no change features - they cause leading NaNs)
        feature_cols = [
            "date", "vix", "log_vix",
            "vix_std_21d", "vix_range", "vix_zscore"
        ]
        
        # Filter available columns
        available_cols = [c for c in feature_cols if c in self.daily_vix.columns]
        
        # Filter to rebalancing dates
        vix_features = self.daily_vix[
            self.daily_vix["date"].isin(rebal_dates)
        ][available_cols].copy()
        
        # Check for missing dates
        matched_dates = set(vix_features["date"])
        missing_dates = [d for d in rebal_dates if d not in matched_dates]
        
        if missing_dates and verbose:
            print(f"Warning: {len(missing_dates)} rebalancing dates have no VIX data")
            print(f"  First missing: {missing_dates[0].strftime('%Y-%m-%d')}")
        
        # Sort by date
        vix_features = vix_features.sort_values("date").reset_index(drop=True)
        
        if verbose:
            self._print_summary(vix_features, len(rebal_dates))
            print("\nFirst 5 rebalancing dates:")
            print(vix_features.head().to_string(index=False))

        return vix_features
    
    def _print_summary(self, vix_features: pd.DataFrame, total_dates: int) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("VIX FEATURE EXTRACTION")
        print("=" * 60)
        print(f"Rebalancing dates requested: {total_dates}")
        print(f"VIX features extracted: {len(vix_features)}")
        print(f"Coverage: {100 * len(vix_features) / total_dates:.1f}%")
        
        print(f"\nVIX statistics:")
        print(f"  VIX Level:")
        print(f"    Mean: {vix_features['vix'].mean():.2f}")
        print(f"    Min: {vix_features['vix'].min():.2f}, Max: {vix_features['vix'].max():.2f}")
        
        if "vix_change_5d" in vix_features.columns:
            change_5d = vix_features["vix_change_5d"].dropna()
            print(f"  VIX 5-day Change:")
            print(f"    Mean: {change_5d.mean()*100:.1f}%")
            print(f"    Min: {change_5d.min()*100:.1f}%, Max: {change_5d.max()*100:.1f}%")
    
    def validate(self, vix_features: pd.DataFrame) -> dict:
        """
        Validate the extracted VIX features.
        
        Args:
            vix_features: DataFrame from extract_features()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_rows": len(vix_features),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing VIX values
        n_missing_vix = vix_features["vix"].isna().sum()
        if n_missing_vix > 0:
            results["issues"].append(f"VIX has {n_missing_vix} missing values")
            results["is_valid"] = False
        
        # Check for duplicate dates
        n_duplicates = vix_features.duplicated(subset=["date"]).sum()
        if n_duplicates > 0:
            results["issues"].append(f"Found {n_duplicates} duplicate dates")
            results["is_valid"] = False
        
        # Check for unreasonable VIX values
        if (vix_features["vix"] < 5).any():
            results["issues"].append("VIX below 5 (unreasonably low)")
        if (vix_features["vix"] > 100).any():
            n_high = (vix_features["vix"] > 100).sum()
            results["issues"].append(f"VIX above 100 on {n_high} dates (extreme but valid)")
        
        # Check chronological order
        if not vix_features["date"].is_monotonic_increasing:
            results["issues"].append("Dates are not in chronological order")

        validation = results
        print(f"Validation: {'  PASSED' if validation['is_valid'] else '  FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results
    
    def get_available_dates(self) -> pd.DatetimeIndex:
        """Return all dates with available VIX data."""
        return pd.DatetimeIndex(self.daily_vix["date"])
    
    def get_feature_columns(self) -> list[str]:
        """Return the list of feature columns (excluding date)."""
        return ["vix", "log_vix", "vix_std_21d", "vix_range", "vix_zscore"]


def plot_vix_features(vix_features: pd.DataFrame, title: str = None) -> None:
    """
    Plot VIX features over time.
    
    Args:
        vix_features: DataFrame from VIXFeatureExtractor.extract_features()
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    dates = pd.to_datetime(vix_features["date"])
    
    # Plot 1: VIX Level
    ax1 = axes[0]
    ax1.plot(dates, vix_features["vix"], color="#2E86AB", linewidth=1.5)
    ax1.fill_between(dates, 0, vix_features["vix"], alpha=0.3, color="#2E86AB")
    ax1.axhline(y=20, color="orange", linestyle="--", alpha=0.7, label="VIX = 20 (avg)")
    ax1.axhline(y=30, color="red", linestyle="--", alpha=0.7, label="VIX = 30 (elevated)")
    ax1.set_ylabel("VIX Level")
    ax1.set_title("VIX Level at Rebalancing Dates")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: VIX Z-Score
    ax2 = axes[1]
    if "vix_zscore" in vix_features.columns:
        zscore = vix_features["vix_zscore"]
        ax2.plot(dates, zscore, color="#A23B72", linewidth=1.5)
        ax2.fill_between(dates, 0, zscore, where=zscore > 0, alpha=0.3, color="red")
        ax2.fill_between(dates, 0, zscore, where=zscore <= 0, alpha=0.3, color="green")
        ax2.axhline(y=0, color="black", linewidth=0.5)
        ax2.axhline(y=2, color="red", linestyle="--", alpha=0.5, label="Z = 2")
        ax2.axhline(y=-2, color="green", linestyle="--", alpha=0.5, label="Z = -2")
        ax2.set_ylabel("Z-Score")
        ax2.set_title("VIX Z-Score (deviation from 21-day mean)")
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)
    
    # Format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date")
    
    if title is None:
        title = f"VIX Features at Rebalancing Dates ({len(vix_features)} periods)"
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.show()

