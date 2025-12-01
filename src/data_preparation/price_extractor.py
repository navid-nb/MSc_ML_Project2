"""
Price series extraction for monthly hedging strategy.

This module extracts daily SPY and put option prices for each rebalancing period,
providing the data needed for ex-post optimal hedge weight calculation.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict


class PriceExtractor:
    """
    Extracts daily price series for SPY and selected put options.
    
    For each monthly rebalancing period, this class retrieves:
    - Daily SPY closing prices
    - Daily put option mid-prices (from bid/ask)
    """

    def __init__(
        self,
        options_df: pd.DataFrame,
        spots_df: pd.DataFrame,
    ):
        """
        Initialize the price extractor.
        
        Args:
            options_df: DataFrame with option prices (from opprcd table)
                       Required columns: date, optionid, best_bid, best_offer
            spots_df: DataFrame with spot prices (from secprd table)
                     Required columns: date, close
        """
        self.options_df = self._prepare_options(options_df)
        self.spots_df = self._prepare_spots(spots_df)

    def _prepare_options(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare options data."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        
        # Ensure optionid is consistently typed as int64
        # This prevents type mismatch issues when joining
        if "optionid" in df.columns:
            df["optionid"] = df["optionid"].astype("int64")
        
        # Calculate mid price if not present
        if "mid_price" not in df.columns:
            df["mid_price"] = (df["best_bid"] + df["best_offer"]) / 2
        
        return df

    def _prepare_spots(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare spot price data."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        
        # Rename close to spy_price for clarity
        if "close" in df.columns and "spy_price" not in df.columns:
            df = df.rename(columns={"close": "spy_price"})
        
        # Keep only one price per date (deduplicate by date)
        return df[["date", "spy_price"]].drop_duplicates(subset=["date"], keep="first")

    def extract_period_prices(
        self,
        contract_schedule: pd.DataFrame,
        rebalancing_dates: pd.DatetimeIndex,
        verbose: bool = True,
    ) -> Dict[pd.Timestamp, pd.DataFrame]:
        """
        Extract daily price series for each rebalancing period.
        
        Args:
            contract_schedule: DataFrame from ContractSelector with selected contracts
            rebalancing_dates: DatetimeIndex of all rebalancing dates
            verbose: Whether to show progress bar
            
        Returns:
            Dictionary mapping rebal_date → DataFrame with columns:
            [date, spy_price, put_price, put_bid, put_ask]
        """
        price_paths = {}
        
        # Ensure dates are sorted
        rebal_dates_sorted = rebalancing_dates.sort_values()
        
        iterator = range(len(rebal_dates_sorted) - 1)
        if verbose:
            iterator = tqdm(iterator, desc="Extracting price series")
        
        for i in iterator:
            period_start = rebal_dates_sorted[i]
            period_end = rebal_dates_sorted[i + 1]
            
            # Get the contract selected for this period
            contract_row = contract_schedule[
                contract_schedule["rebal_date"] == period_start
            ]
            
            if contract_row.empty:
                continue
            
            optionid = contract_row["optionid"].iloc[0]
            
            # Extract prices for this period
            period_prices = self._extract_single_period(
                optionid=optionid,
                period_start=period_start,
                period_end=period_end,
            )
            
            if period_prices is not None and len(period_prices) > 0:
                price_paths[period_start] = period_prices
        
        if verbose:
            self._print_summary(price_paths)
        
        return price_paths

    def _extract_single_period(
        self,
        optionid: float,
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> pd.DataFrame | None:
        """
        Extract prices for a single rebalancing period.
        
        Args:
            optionid: The option ID to track
            period_start: Start date of period (inclusive)
            period_end: End date of period (exclusive)
            
        Returns:
            DataFrame with daily prices, or None if no data
        """
        # Get SPY prices for the period
        spy_mask = (
            (self.spots_df["date"] >= period_start) &
            (self.spots_df["date"] < period_end)
        )
        spy_prices = self.spots_df[spy_mask].copy()
        
        if spy_prices.empty:
            return None
        
        # Ensure optionid is int64 for consistent comparison
        optionid_int = int(optionid)
        
        # Get put option prices for the period
        put_mask = (
            (self.options_df["optionid"] == optionid_int) &
            (self.options_df["date"] >= period_start) &
            (self.options_df["date"] < period_end)
        )
        put_prices = self.options_df[put_mask][
            ["date", "mid_price", "best_bid", "best_offer"]
        ].copy()
        
        # Deduplicate by date (keep first occurrence if multiple records per day)
        put_prices = put_prices.drop_duplicates(subset=["date"], keep="first")
        
        put_prices = put_prices.rename(columns={
            "mid_price": "put_price",
            "best_bid": "put_bid",
            "best_offer": "put_ask",
        })
        
        # Merge SPY and put prices
        merged = spy_prices.merge(put_prices, on="date", how="left")
        merged = merged.sort_values("date").reset_index(drop=True)
        
        # Handle missing put prices
        merged = self._handle_missing_prices(merged)
        
        return merged

    def _handle_missing_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing put prices using forward fill, then backward fill.
        
        This is a reasonable approach since option prices don't change
        dramatically day-to-day in normal conditions.
        """
        df = df.copy()
        
        # Count missing before
        missing_before = df["put_price"].isna().sum()
        
        # Forward fill, then backward fill
        for col in ["put_price", "put_bid", "put_ask"]:
            df[col] = df[col].ffill().bfill()
        
        # If still missing (shouldn't happen), use 0 as last resort
        df = df.fillna(0)
        
        return df

    def _print_summary(self, price_paths: Dict[pd.Timestamp, pd.DataFrame]) -> None:
        """Print summary statistics."""
        print(f"\n{'=' * 60}")
        print("PRICE EXTRACTION SUMMARY")
        print("=" * 60)
        print(f"Total periods extracted: {len(price_paths)}")
        
        if not price_paths:
            return
        
        # Calculate statistics
        trading_days = [len(df) for df in price_paths.values()]
        missing_puts = [
            df["put_price"].isna().sum() + (df["put_price"] == 0).sum()
            for df in price_paths.values()
        ]
        
        print(f"\nTrading days per period:")
        print(f"  Mean: {np.mean(trading_days):.1f}")
        print(f"  Min:  {np.min(trading_days)}")
        print(f"  Max:  {np.max(trading_days)}")
        
        total_missing = sum(missing_puts)
        total_days = sum(trading_days)
        print(f"\nMissing put prices:")
        print(f"  Total: {total_missing} / {total_days} ({100*total_missing/total_days:.2f}%)")

    @staticmethod
    def validate(price_paths: Dict[pd.Timestamp, pd.DataFrame]) -> dict:
        """
        Validate the extracted price paths.
        
        Args:
            price_paths: Dictionary from extract_period_prices()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_periods": len(price_paths),
            "is_valid": True,
            "issues": [],
            "stats": {},
        }
        
        if not price_paths:
            results["issues"].append("No price paths extracted")
            results["is_valid"] = False
            return results
        
        trading_days = []
        missing_spy = 0
        missing_put = 0
        zero_put = 0
        
        for rebal_date, df in price_paths.items():
            trading_days.append(len(df))
            
            # Check for missing SPY prices
            spy_missing = df["spy_price"].isna().sum()
            if spy_missing > 0:
                missing_spy += spy_missing
                results["issues"].append(
                    f"Period {rebal_date.strftime('%Y-%m-%d')}: {spy_missing} missing SPY prices"
                )
                results["is_valid"] = False
            
            # Check for missing/zero put prices
            put_missing = df["put_price"].isna().sum()
            put_zero = (df["put_price"] == 0).sum()
            missing_put += put_missing
            zero_put += put_zero
            
            # Check for sufficient trading days (at least 15)
            if len(df) < 15:
                results["issues"].append(
                    f"Period {rebal_date.strftime('%Y-%m-%d')}: Only {len(df)} trading days"
                )
        
        results["stats"] = {
            "mean_trading_days": np.mean(trading_days),
            "min_trading_days": np.min(trading_days),
            "max_trading_days": np.max(trading_days),
            "missing_spy_prices": missing_spy,
            "missing_put_prices": missing_put,
            "zero_put_prices": zero_put,
        }
        
        # Allow some missing put prices (common in illiquid options)
        total_days = sum(trading_days)
        if missing_put / total_days > 0.10:  # More than 10% missing is concerning
            results["issues"].append(
                f"High missing put price rate: {missing_put}/{total_days} ({100*missing_put/total_days:.1f}%)"
            )

        validation = results
        print("=" * 60)
        print("PRICE EXTRACTION VALIDATION")
        print("=" * 60)
        print(f"Total periods: {validation['total_periods']}")
        print(f"Validation passed: {'  YES' if validation['is_valid'] else '  NO'}")

        print(f"\nStatistics:")
        for key, value in validation['stats'].items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")

        if validation['issues']:
            print(f"\nIssues found ({len(validation['issues'])}):")
            for issue in validation['issues'][:10]:
                print(f"  - {issue}")
            if len(validation['issues']) > 10:
                print(f"  ... and {len(validation['issues']) - 10} more")
        else:
            print("\nNo issues found!")

        return results

    @staticmethod
    def to_dataframe(
            price_paths: Dict[pd.Timestamp, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Convert price paths dictionary to a single DataFrame.
        
        Args:
            price_paths: Dictionary from extract_period_prices()
            
        Returns:
            DataFrame with columns: [rebal_date, date, spy_price, put_price, ...]
        """
        dfs = []
        for rebal_date, df in price_paths.items():
            df = df.copy()
            df["rebal_date"] = rebal_date
            dfs.append(df)
        
        if not dfs:
            return pd.DataFrame()
        
        combined = pd.concat(dfs, ignore_index=True)
        
        # Reorder columns
        cols = ["rebal_date", "date", "spy_price", "put_price", "put_bid", "put_ask"]
        cols = [c for c in cols if c in combined.columns]

        all_prices_df = combined[cols]
        print("=" * 60)
        print("COMBINED PRICE DATA")
        print("=" * 60)
        print(f"Total observations: {len(all_prices_df):,}")
        print(f"Periods: {all_prices_df['rebal_date'].nunique()}")
        print(
            f"Date range: {all_prices_df['date'].min().strftime('%Y-%m-%d')} to {all_prices_df['date'].max().strftime('%Y-%m-%d')}")

        print(f"\nSample rows:")
        print(all_prices_df.sample(10, random_state=42).to_string(index=False))

        return all_prices_df
