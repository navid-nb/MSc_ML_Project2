"""
Contract characteristics feature extraction for XGBoost hedging strategy.

This module extracts features from the selected put option contracts:
- Moneyness (K/S): How far OTM the put is
- Days to maturity: Time until expiration
- Put implied volatility: Market's expectation of volatility for this strike

These features help the model understand the "quality" of the hedge:
- Deep OTM puts are cheaper but provide less protection
- Longer maturity puts have more time value
- High IV puts are more expensive (during stress periods)
"""

import pandas as pd
import numpy as np


class ContractFeatureExtractor:
    """
    Extracts contract characteristic features from the contract schedule.
    
    The contract_schedule is the output of ContractSelector.select_contracts(),
    which contains the selected put option for each rebalancing date.
    """
    
    def __init__(self, contract_schedule: pd.DataFrame):
        """
        Initialize with contract schedule from Task 1.2.
        
        Args:
            contract_schedule: DataFrame from ContractSelector.select_contracts()
                              Required columns: rebal_date, moneyness, days_to_maturity
                              Optional columns: impl_volatility, mid_price, spot_price
        """
        self.contract_schedule = self._prepare_contracts(contract_schedule)
    
    def _prepare_contracts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and validate the contract schedule DataFrame."""
        df = df.copy()
        
        # Handle date column naming
        if "rebal_date" in df.columns:
            df = df.rename(columns={"rebal_date": "date"})
        
        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])
        
        # Validate required columns
        required_cols = ["date", "moneyness", "days_to_maturity"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=["date"], keep="first")
        
        # Add derived features
        # Relative put cost (mid_price / spot_price) if available
        if "mid_price" in df.columns and "spot_price" in df.columns:
            df["put_cost_pct"] = df["mid_price"] / df["spot_price"] * 100
        
        # Log moneyness (useful for modeling)
        df["log_moneyness"] = np.log(df["moneyness"])
        
        print(f"Prepared contract data: {len(df)} rebalancing dates")
        
        return df
    
    def extract_features(
        self,
        rebalancing_dates: pd.DatetimeIndex = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Extract contract features.
        
        Args:
            rebalancing_dates: Optional DatetimeIndex to filter to specific dates.
                              If None, returns all dates in contract_schedule.
            verbose: Whether to print summary
            
        Returns:
            DataFrame with contract features for each rebalancing date
        """
        # Define feature columns to extract
        feature_cols = [
            "date", "moneyness", "log_moneyness", "days_to_maturity"
        ]
        
        # Add optional columns if available
        optional_cols = ["impl_volatility", "put_cost_pct", "strike_price", "spot_price"]
        for col in optional_cols:
            if col in self.contract_schedule.columns:
                feature_cols.append(col)
        
        # Start with all data
        contract_features = self.contract_schedule[feature_cols].copy()
        
        # Filter to specific dates if provided
        if rebalancing_dates is not None:
            rebal_dates = pd.to_datetime(rebalancing_dates)
            contract_features = contract_features[
                contract_features["date"].isin(rebal_dates)
            ].copy()
            
            # Check for missing dates
            matched_dates = set(contract_features["date"])
            missing_dates = [d for d in rebal_dates if d not in matched_dates]
            
            if missing_dates and verbose:
                print(f"Warning: {len(missing_dates)} rebalancing dates have no contract data")
        
        # Sort by date
        contract_features = contract_features.sort_values("date").reset_index(drop=True)
        
        if verbose:
            self._print_summary(contract_features)
            # Display sample
            print("\nFirst 5 rebalancing dates:")
            print(contract_features.head().to_string(index=False))
        
        return contract_features
    
    def _print_summary(self, contract_features: pd.DataFrame) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("CONTRACT FEATURE EXTRACTION")
        print("=" * 60)
        print(f"Contracts extracted: {len(contract_features)}")
        
        print(f"\nMoneyness (K/S):")
        print(f"  Mean: {contract_features['moneyness'].mean():.3f}")
        print(f"  Min: {contract_features['moneyness'].min():.3f}, Max: {contract_features['moneyness'].max():.3f}")
        
        print(f"\nDays to Maturity:")
        print(f"  Mean: {contract_features['days_to_maturity'].mean():.1f}")
        print(f"  Min: {contract_features['days_to_maturity'].min()}, Max: {contract_features['days_to_maturity'].max()}")
        
        if "impl_volatility" in contract_features.columns:
            iv = contract_features["impl_volatility"].dropna()
            if len(iv) > 0:
                print(f"\nPut Implied Volatility:")
                print(f"  Mean: {iv.mean()*100:.1f}%")
                print(f"  Min: {iv.min()*100:.1f}%, Max: {iv.max()*100:.1f}%")
    
    @staticmethod
    def validate(contract_features: pd.DataFrame) -> dict:
        """
        Validate the extracted contract features.
        
        Args:
            contract_features: DataFrame from extract_features()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_rows": len(contract_features),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing moneyness values
        n_missing = contract_features["moneyness"].isna().sum()
        if n_missing > 0:
            results["issues"].append(f"Moneyness has {n_missing} missing values")
            results["is_valid"] = False
        
        # Check for duplicate dates
        n_duplicates = contract_features.duplicated(subset=["date"]).sum()
        if n_duplicates > 0:
            results["issues"].append(f"Found {n_duplicates} duplicate dates")
            results["is_valid"] = False
        
        # Check moneyness range (should be OTM puts: 0.85 - 1.00)
        moneyness = contract_features["moneyness"]
        if (moneyness < 0.80).any():
            n_low = (moneyness < 0.80).sum()
            results["issues"].append(f"Moneyness below 0.80 on {n_low} dates (very deep OTM)")
        if (moneyness >= 1.00).any():
            n_high = (moneyness >= 1.00).sum()
            results["issues"].append(f"Moneyness >= 1.00 on {n_high} dates (ITM, should be OTM)")
            results["is_valid"] = False
        
        # Check days to maturity range
        dtm = contract_features["days_to_maturity"]
        if (dtm < 21).any():
            n_short = (dtm < 21).sum()
            results["issues"].append(f"Days to maturity < 21 on {n_short} dates")
        if (dtm > 60).any():
            n_long = (dtm > 60).sum()
            results["issues"].append(f"Days to maturity > 60 on {n_long} dates")
        
        # Check chronological order
        if not contract_features["date"].is_monotonic_increasing:
            results["issues"].append("Dates are not in chronological order")

        validation = results
        print(f"Validation: {'  PASSED' if validation['is_valid'] else '  FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results
    
    def get_feature_columns(self) -> list[str]:
        """Return the list of feature columns (excluding date)."""
        base_features = ["moneyness", "log_moneyness", "days_to_maturity"]
        optional_features = ["impl_volatility", "put_cost_pct"]
        
        available = base_features.copy()
        for col in optional_features:
            if col in self.contract_schedule.columns:
                available.append(col)
        
        return available


def plot_contract_features(contract_features: pd.DataFrame, title: str = None) -> None:
    """
    Plot contract characteristic features over time.
    
    Args:
        contract_features: DataFrame from ContractFeatureExtractor.extract_features()
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    n_plots = 2
    if "impl_volatility" in contract_features.columns:
        n_plots = 3
    
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
    
    dates = pd.to_datetime(contract_features["date"])
    
    # Plot 1: Moneyness
    ax1 = axes[0]
    ax1.plot(dates, contract_features["moneyness"], color="#2E86AB", 
             linewidth=1.5, marker='o', markersize=3, alpha=0.7)
    ax1.axhline(y=0.95, color="orange", linestyle="--", alpha=0.7, label="95% (5% OTM)")
    ax1.axhline(y=0.90, color="red", linestyle="--", alpha=0.7, label="90% (10% OTM)")
    ax1.set_ylabel("Moneyness (K/S)")
    ax1.set_title("Selected Put Moneyness")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.84, 1.01)
    
    # Plot 2: Days to Maturity
    ax2 = axes[1]
    ax2.bar(dates, contract_features["days_to_maturity"], color="#A23B72", 
            alpha=0.7, width=20)
    ax2.axhline(y=21, color="green", linestyle="--", alpha=0.7, label="21 days (min)")
    ax2.axhline(y=30, color="orange", linestyle="--", alpha=0.7, label="30 days (target)")
    ax2.set_ylabel("Days to Maturity")
    ax2.set_title("Selected Put Time to Expiration")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Implied Volatility (if available)
    if "impl_volatility" in contract_features.columns:
        ax3 = axes[2]
        iv = contract_features["impl_volatility"] * 100
        ax3.plot(dates, iv, color="#F18F01", linewidth=1.5, 
                marker='o', markersize=3, alpha=0.7)
        ax3.fill_between(dates, 0, iv, alpha=0.3, color="#F18F01")
        ax3.set_ylabel("Implied Volatility (%)")
        ax3.set_title("Selected Put Implied Volatility")
        ax3.grid(True, alpha=0.3)
    
    # Format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date")
    
    if title is None:
        title = f"Contract Characteristics ({len(contract_features)} periods)"
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.show()

