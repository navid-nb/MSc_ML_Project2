"""
Realized Volatility Calculator using TAQ 1-minute data.

This module computes daily realized volatility from high-frequency price data
using the subsampling approach to mitigate microstructure noise.

Key methodology:
- Uses 5-minute subsampling to avoid bid-ask bounce and price discretization
- Computes sum of squared log returns (Realized Variance)
- Annualizes the result (sqrt(252) scaling)

Reference: See B2_Aspects_of_Volatility.md for theoretical background.
"""

import pandas as pd
import numpy as np
from typing import Optional
from tqdm import tqdm


class RealizedVolCalculator:
    """
    Calculates daily realized volatility from intraday price data.
    
    Uses the subsampling approach with 5-minute intervals to reduce
    microstructure noise (bid-ask bounce, price discretization).
    
    Methodology:
    1. Compute k-minute log returns (default k=5)
    2. Sum squared returns for each day (Realized Variance)
    3. Annualize: RVol = sqrt(RV * 252)
    """
    
    def __init__(self, sampling_minutes: int = 5, annualize: bool = True):
        """
        Initialize the calculator.
        
        Args:
            sampling_minutes: Sampling frequency in minutes (default: 5)
                             Higher values reduce noise but lose information.
            annualize: Whether to annualize the volatility (default: True)
        """
        self.sampling_minutes = sampling_minutes
        self.annualize = annualize
    
    def run(self, taq_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
        """
        Compute daily realized volatility from TAQ data.
        
        Args:
            taq_df: DataFrame with high-frequency price data.
                   Required columns: date (or datetime), price (or close)
            verbose: Whether to print progress
            
        Returns:
            DataFrame with columns: date, rv (realized variance), rvol (volatility)
        """
        df = self._prepare_data(taq_df)
        
        if verbose:
            print(f"Computing realized volatility (sampling: {self.sampling_minutes} min)...")
            print(f"Data range: {df['date'].min()} to {df['date'].max()}")
        
        # Group by date and compute daily RV
        daily_rv = []
        
        # Use tqdm for progress if verbose
        date_groups = list(df.groupby("date"))
        iterator = tqdm(date_groups, desc="Computing RV") if verbose else date_groups
        
        for date, day_data in iterator:
            rv = self._compute_daily_rv(day_data)
            if rv is not None:
                daily_rv.append({
                    "date": date,
                    "rv": rv,
                })
        
        result_df = pd.DataFrame(daily_rv)
        
        # Compute volatility (annualized if requested)
        if self.annualize:
            result_df["rvol"] = np.sqrt(result_df["rv"] * 252)
        else:
            result_df["rvol"] = np.sqrt(result_df["rv"])
        
        result_df = result_df.sort_values("date").reset_index(drop=True)
        
        if verbose:
            print(f"Computed RVol for {len(result_df)} trading days")
            print(f"Mean annualized RVol: {result_df['rvol'].mean()*100:.1f}%")
            print(f"\nDaily RVol computed: {len(result_df)} days")
            print(result_df.head())

        return result_df
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and validate TAQ data."""
        df = df.copy()
        
        # Handle various column naming conventions
        # Date column
        if "datetime" in df.columns:
            df["timestamp"] = pd.to_datetime(df["datetime"])
        elif "date" in df.columns and "time" in df.columns:
            df["timestamp"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
        elif "date" in df.columns:
            df["timestamp"] = pd.to_datetime(df["date"])
        else:
            raise ValueError("Could not find date/datetime column in TAQ data")
        
        # Extract date for grouping
        df["date"] = df["timestamp"].dt.date
        df["date"] = pd.to_datetime(df["date"])
        
        # Price column
        if "price" in df.columns:
            df["close"] = df["price"]
        elif "close" not in df.columns:
            raise ValueError("Could not find price/close column in TAQ data")
        
        # Sort by timestamp
        df = df.sort_values("timestamp").reset_index(drop=True)
        
        # Filter to market hours (9:30 - 16:00)
        if "timestamp" in df.columns:
            hour = df["timestamp"].dt.hour
            minute = df["timestamp"].dt.minute
            market_open = (hour > 9) | ((hour == 9) & (minute >= 30))
            market_close = hour < 16
            df = df[market_open & market_close].copy()
        
        return df
    
    def _compute_daily_rv(self, day_data: pd.DataFrame) -> Optional[float]:
        """
        Compute realized variance for a single day using subsampling.
        
        Args:
            day_data: DataFrame with intraday prices for one day
            
        Returns:
            Daily realized variance (not annualized)
        """
        if len(day_data) < 10:  # Need at least some data points
            return None
        
        # Sort by timestamp
        day_data = day_data.sort_values("timestamp").reset_index(drop=True)
        
        # Subsample at k-minute intervals
        # Get the first observation of each k-minute interval
        day_data["minute_of_day"] = (
            day_data["timestamp"].dt.hour * 60 + 
            day_data["timestamp"].dt.minute
        )
        day_data["interval"] = day_data["minute_of_day"] // self.sampling_minutes
        
        # Get first price of each interval
        sampled = day_data.groupby("interval").first().reset_index()
        
        if len(sampled) < 2:
            return None
        
        # Compute log returns
        log_returns = np.diff(np.log(sampled["close"].values))
        
        # Realized Variance = sum of squared returns
        rv = np.sum(log_returns ** 2)
        
        return rv
    
    def compute_bipower_variation(self, day_data: pd.DataFrame) -> Optional[float]:
        """
        Compute bipower variation for a single day.
        
        BV is robust to jumps and estimates only the continuous component.
        BV = (π/2) * Σ |R_i| * |R_{i-1}|
        
        Args:
            day_data: DataFrame with intraday prices for one day
            
        Returns:
            Daily bipower variation (not annualized)
        """
        if len(day_data) < 10:
            return None
        
        # Sort by timestamp
        day_data = day_data.sort_values("timestamp").reset_index(drop=True)
        
        # Subsample
        day_data["minute_of_day"] = (
            day_data["timestamp"].dt.hour * 60 + 
            day_data["timestamp"].dt.minute
        )
        day_data["interval"] = day_data["minute_of_day"] // self.sampling_minutes
        sampled = day_data.groupby("interval").first().reset_index()
        
        if len(sampled) < 3:
            return None
        
        # Compute log returns
        log_returns = np.diff(np.log(sampled["close"].values))
        
        # Bipower Variation
        abs_returns = np.abs(log_returns)
        bv = (np.pi / 2) * np.sum(abs_returns[1:] * abs_returns[:-1])
        
        return bv


def compute_realized_volatility_from_daily(
    daily_prices: pd.DataFrame,
    window: int = 21,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Alternative: Compute realized volatility from daily close prices.
    
    This is a simpler approach when TAQ data is not available.
    Uses trailing window of daily returns.
    
    Args:
        daily_prices: DataFrame with date and close columns
        window: Number of days for rolling window
        annualize: Whether to annualize (multiply by sqrt(252))
        
    Returns:
        DataFrame with date and rvol columns
    """
    df = daily_prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    
    # Compute log returns
    df["log_return"] = np.log(df["close"]).diff()
    
    # Rolling realized volatility
    df["rv"] = df["log_return"].rolling(window=window, min_periods=5).var()
    
    if annualize:
        df["rvol"] = np.sqrt(df["rv"] * 252)
    else:
        df["rvol"] = np.sqrt(df["rv"])
    
    return df[["date", "rv", "rvol"]].dropna()
