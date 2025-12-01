"""
Contract selection for monthly hedging strategy.

This module handles the selection of the optimal put option contract for each
rebalancing date based on maturity and moneyness criteria.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm


class ContractSelector:
    """
    Selects the optimal put option contract for hedging at each rebalancing date.
    
    Selection criteria:
    1. Maturity: Select expiry closest to (but > 21 days) from rebalancing date
    2. Strike: Select OTM put (K < S) with moneyness (K/S) closest to 1.0
    """

    def __init__(
        self,
        options_df: pd.DataFrame,
        spots_df: pd.DataFrame,
        min_days_to_expiry: int = 21,
        max_days_to_expiry: int = 60,
        min_moneyness: float = 0.85,
        max_moneyness: float = 1.00,
    ):
        """
        Initialize the contract selector.
        
        Args:
            options_df: DataFrame with option prices (from opprcd table)
                       Required columns: date, exdate, cp_flag, strike_price,
                                        best_bid, best_offer, impl_volatility,
                                        volume, open_interest, optionid
            spots_df: DataFrame with spot prices (from secprd table)
                     Required columns: date, close
            min_days_to_expiry: Minimum days to expiration (default: 21)
            max_days_to_expiry: Maximum days to expiration (default: 60)
            min_moneyness: Minimum K/S ratio (default: 0.85)
            max_moneyness: Maximum K/S ratio for OTM puts (default: 1.00)
        """
        self.options_df = self._prepare_options(options_df)
        self.spots_df = self._prepare_spots(spots_df)
        
        self.min_days = min_days_to_expiry
        self.max_days = max_days_to_expiry
        self.min_moneyness = min_moneyness
        self.max_moneyness = max_moneyness

    def _prepare_options(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare options data with required columns and filters."""
        df = df.copy()
        
        # Ensure datetime columns
        df["date"] = pd.to_datetime(df["date"])
        df["exdate"] = pd.to_datetime(df["exdate"])
        
        # Ensure optionid is consistently typed as int64
        # This prevents type mismatch issues when joining with PriceExtractor
        if "optionid" in df.columns:
            df["optionid"] = df["optionid"].astype("int64")
        
        # Calculate days to maturity if not present
        if "days_to_maturity" not in df.columns:
            df["days_to_maturity"] = (df["exdate"] - df["date"]).dt.days
        
        # Normalize strike price if needed (OptionMetrics uses /1000 scaling)
        if df["strike_price"].median() > 1000:
            df["strike_price"] = df["strike_price"] / 1000.0
        
        # Filter for puts only
        df = df[df["cp_flag"] == "P"].copy()
        
        # Calculate mid price
        df["mid_price"] = (df["best_bid"] + df["best_offer"]) / 2
        
        return df

    def _prepare_spots(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare spot price data."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        
        # Rename close to spot_price for clarity
        if "close" in df.columns and "spot_price" not in df.columns:
            df = df.rename(columns={"close": "spot_price"})
        
        return df[["date", "spot_price"]]

    def select_contracts(
        self,
        periods_df: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Select the optimal put contract for each rebalancing date.
        
        Args:
            rebalancing_dates: DatetimeIndex of rebalancing dates
            verbose: Whether to show progress bar
            
        Returns:
            DataFrame with selected contract for each rebalancing date
        """
        results = []
        
        iterator = tqdm(periods_df.iterrows(), total=len(periods_df), desc="Selecting contracts") if verbose else periods_df.iterrows()
        
        for _, row in iterator:
            contract = self._select_single_contract(rebal_date=row["period_start"], period_end_date=row["period_end"])
            if contract is not None:
                results.append(contract)
        
        if not results:
            raise ValueError("No contracts could be selected for any rebalancing date")
        
        result_df = pd.DataFrame(results)
        
        # if verbose:
            # self.print_summary(result_df)

        return result_df

    def _select_single_contract(self, rebal_date: pd.Timestamp, period_end_date: pd.Timestamp) -> dict | None:
        """
        Select the optimal contract for a single rebalancing date.
        
        Args:
            rebal_date: The rebalancing date
            
        Returns:
            Dictionary with contract details, or None if no valid contract found
        """
        # Get spot price for this date
        spot_row = self.spots_df[self.spots_df["date"] == rebal_date]
        if spot_row.empty:
            return None
        spot_price = spot_row["spot_price"].iloc[0]
        
        # Filter options for this date
        day_options = self.options_df[self.options_df["date"] == rebal_date].copy()
        if day_options.empty:
            return None
        
        # Apply filters
        # 1. Days to maturity filter
        day_options = day_options[
            # (day_options["days_to_maturity"] > self.min_days) &
            (day_options['exdate'] > period_end_date) &
            (day_options["days_to_maturity"] <= self.max_days)
        ]
        if day_options.empty:
            return None
        
        # 2. Calculate moneyness (K/S)
        day_options["moneyness"] = day_options["strike_price"] / spot_price
        
        # 3. Filter for OTM puts (K < S means moneyness < 1)
        day_options = day_options[
            (day_options["moneyness"] >= self.min_moneyness) &
            (day_options["moneyness"] < self.max_moneyness)
        ]
        if day_options.empty:
            return None
        
        # 4. Liquidity filter (positive volume and OI)
        day_options = day_options[
            (day_options["volume"] > 0) &
            (day_options["open_interest"] > 0) &
            (day_options["best_bid"] > 0) &
            (day_options["best_offer"] > 0)
        ]
        if day_options.empty:
            return None
        
        # Step 1: Find expiry closest to min_days (but > min_days)
        unique_expiries = day_options["exdate"].unique()
        expiry_days = pd.DataFrame({
            "exdate": unique_expiries,
            "days": [(exp - rebal_date).days for exp in unique_expiries]
        })
        # Get expiry with minimum days (closest to 21 but > 21)
        target_expiry = expiry_days.loc[expiry_days["days"].idxmin(), "exdate"]
        
        # Step 2: Among options with target expiry, find strike closest to ATM
        expiry_options = day_options[day_options["exdate"] == target_expiry]
        
        # Find option with moneyness closest to 1.0 (closest to ATM while OTM)
        expiry_options = expiry_options.copy()
        expiry_options["distance_to_atm"] = (1.0 - expiry_options["moneyness"]).abs()
        best_option = expiry_options.loc[expiry_options["distance_to_atm"].idxmin()]
        
        return {
            "rebal_date": rebal_date,
            "optionid": best_option.get("optionid", None),
            "exdate": best_option["exdate"],
            "days_to_maturity": best_option["days_to_maturity"],
            "strike_price": best_option["strike_price"],
            "spot_price": spot_price,
            "moneyness": best_option["moneyness"],
            "best_bid": best_option["best_bid"],
            "best_offer": best_option["best_offer"],
            "mid_price": best_option["mid_price"],
            "impl_volatility": best_option.get("impl_volatility", np.nan),
            "volume": best_option.get("volume", 0),
            "open_interest": best_option.get("open_interest", 0),
        }

    @staticmethod
    def print_summary(rebalancing_dates: pd.DatetimeIndex, contract_schedule: pd.DataFrame, validation: pd.DataFrame) -> None:
        """Print summary statistics for selected contracts."""
        print("First 5 contracts:")
        display_cols = ['rebal_date', 'exdate', 'days_to_maturity', 'strike_price',
                        'spot_price', 'moneyness', 'mid_price', 'impl_volatility']
        print(contract_schedule[display_cols].head().to_string(index=False))

        print("\nLast 5 contracts:")
        print(contract_schedule[display_cols].tail().to_string(index=False))

        # Sample some contracts from different years
        print("\nSample contracts from different periods:")
        for year in [2010, 2015, 2020, 2024]:
            year_contracts = contract_schedule[
                contract_schedule['rebal_date'].dt.year == year
                ]
            if len(year_contracts) > 0:
                sample = year_contracts.iloc[0]
                print(f"  {year}: K=${sample['strike_price']:.2f}, S=${sample['spot_price']:.2f}, "
                      f"K/S={sample['moneyness']:.4f}, DTM={sample['days_to_maturity']}, "
                      f"Price=${sample['mid_price']:.2f}")

        print("=" * 60)
        print("CONTRACT VALIDATION RESULTS")
        print("=" * 60)
        print(f"Total contracts: {validation['total_contracts']}")
        print(f"Validation passed: {'   YES' if validation['is_valid'] else '✗ NO'}")

        if validation['issues']:
            print("\nIssues found:")
            for issue in validation['issues']:
                print(f"  - {issue}")
        else:
            print("\nNo issues found!")

        # Additional checks
        print(f"\nCoverage check:")
        print(f"  Rebalancing dates: {len(rebalancing_dates)}")
        print(f"  Contracts selected: {len(contract_schedule)}")
        print(f"  Missing: {len(rebalancing_dates) - len(contract_schedule)}")

    def validate(self, contract_df: pd.DataFrame) -> dict:
        """
        Validate the selected contracts.
        
        Args:
            contract_df: DataFrame from select_contracts()
            
        Returns:
            Dictionary with validation results
        """
        results = {
            "total_contracts": len(contract_df),
            "is_valid": True,
            "issues": [],
        }
        
        # Check for missing values
        critical_cols = ["rebal_date", "strike_price", "exdate", "mid_price"]
        for col in critical_cols:
            if contract_df[col].isna().any():
                results["issues"].append(f"Missing values in {col}")
                results["is_valid"] = False
        
        # Check days to maturity bounds
        invalid_dtm = contract_df[
            (contract_df["days_to_maturity"] <= self.min_days) |
            (contract_df["days_to_maturity"] > self.max_days)
        ]
        if len(invalid_dtm) > 0:
            results["issues"].append(
                f"{len(invalid_dtm)} contracts outside days_to_maturity bounds"
            )
            results["is_valid"] = False
        
        # Check moneyness bounds (should be OTM: < 1.0)
        invalid_moneyness = contract_df[contract_df["moneyness"] >= 1.0]
        if len(invalid_moneyness) > 0:
            results["issues"].append(
                f"{len(invalid_moneyness)} contracts are ITM (moneyness >= 1.0)"
            )
            results["is_valid"] = False
        
        # Check for zero prices
        zero_prices = contract_df[contract_df["mid_price"] <= 0]
        if len(zero_prices) > 0:
            results["issues"].append(f"{len(zero_prices)} contracts with zero/negative price")
            results["is_valid"] = False
        
        # Check chronological order
        if not contract_df["rebal_date"].is_monotonic_increasing:
            results["issues"].append("Rebalancing dates are not in chronological order")
            results["is_valid"] = False

        return results

