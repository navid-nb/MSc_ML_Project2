"""
Rebalancing schedule generation for hedging strategy.

This module handles the generation of rebalancing dates:
- Monthly: first trading day of each month (for backtesting)
- Weekly: every N trading days (for training data augmentation)
"""

import pandas as pd
import numpy as np


class RebalancingSchedule:
    """
    Generates a schedule of monthly rebalancing dates.
    
    The rebalancing occurs on the first trading day of each calendar month.
    This aligns with standard institutional portfolio management practices.
    """

    def __init__(self, trading_dates: pd.Series | pd.DatetimeIndex):
        """
        Initialize with a series of valid trading dates.
        
        Args:
            trading_dates: Series or DatetimeIndex of valid trading dates
                          (typically from secprd table)
        """
        # Convert to DatetimeIndex for consistent attribute access
        self.trading_dates = pd.DatetimeIndex(pd.to_datetime(trading_dates)).sort_values()
        
        if len(self.trading_dates) == 0:
            raise ValueError("trading_dates cannot be empty")

    def generate(
        self,
        start_date: str | pd.Timestamp = None,
        end_date: str | pd.Timestamp = None,
    ) -> pd.DatetimeIndex:
        """
        Generate rebalancing dates (first trading day of each month).
        
        Args:
            start_date: Optional start date filter (inclusive)
            end_date: Optional end date filter (inclusive)
            
        Returns:
            DatetimeIndex of rebalancing dates
        """
        dates = self.trading_dates.copy()
        
        # Apply date filters if provided
        if start_date is not None:
            start_date = pd.to_datetime(start_date)
            dates = dates[dates >= start_date]
            
        if end_date is not None:
            end_date = pd.to_datetime(end_date)
            dates = dates[dates <= end_date]
        
        if len(dates) == 0:
            raise ValueError(f"No trading dates found in range {start_date} to {end_date}")
        
        # Convert to DataFrame for groupby
        df = pd.DataFrame({"date": dates})
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        
        # Get first trading day of each month
        rebalancing_dates = (
            df.groupby(["year", "month"])["date"]
            .first()
            .reset_index(drop=True)
        )
        
        return pd.DatetimeIndex(rebalancing_dates)

    def generate_weekly(
        self,
        start_date: str | pd.Timestamp = None,
        end_date: str | pd.Timestamp = None,
        frequency: int = 5,
    ) -> pd.DatetimeIndex:
        """
        Generate rebalancing dates every N trading days.
        
        This is used for training data augmentation - more samples than monthly,
        but the actual backtesting still uses monthly rebalancing.
        
        Args:
            start_date: Optional start date filter (inclusive)
            end_date: Optional end date filter (inclusive)
            frequency: Number of trading days between samples (default: 5 = weekly)
            
        Returns:
            DatetimeIndex of rebalancing dates (every N trading days)
        """
        dates = self.trading_dates.copy()
        
        # Apply date filters if provided
        if start_date is not None:
            start_date = pd.to_datetime(start_date)
            dates = dates[dates >= start_date]
            
        if end_date is not None:
            end_date = pd.to_datetime(end_date)
            dates = dates[dates <= end_date]
        
        if len(dates) == 0:
            raise ValueError(f"No trading dates found in range {start_date} to {end_date}")
        
        # Select every Nth trading day
        weekly_dates = dates[::frequency]
        
        return pd.DatetimeIndex(weekly_dates)

    def get_periods(
        self,
        start_date: str | pd.Timestamp = None,
        end_date: str | pd.Timestamp = None,
    ) -> pd.DataFrame:
        """
        Generate rebalancing periods with start and end dates.
        
        Each period runs from one rebalancing date to the next.
        
        Args:
            start_date: Optional start date filter
            end_date: Optional end date filter
            
        Returns:
            DataFrame with columns: [period_start, period_end, trading_days]
        """
        rebal_dates = self.generate(start_date, end_date)
        
        periods = []
        for i in range(len(rebal_dates) - 1):
            period_start = rebal_dates[i]
            period_end = rebal_dates[i + 1]
            
            # Count trading days in this period
            mask = (self.trading_dates >= period_start) & (self.trading_dates < period_end)
            trading_days = mask.sum()
            
            periods.append({
                "period_start": period_start,
                "period_end": period_end,
                "trading_days": trading_days,
            })

        periods_df = pd.DataFrame(periods)

        print(f"Generated {len(periods_df)} rebalancing periods")
        print(f"\nTrading days per period statistics:")
        print(periods_df['trading_days'].describe())

        print(f"\nFirst 5 periods:")
        print(periods_df.head().to_string(index=False))

        print(f"\nLast 5 periods:")
        print(periods_df.tail().to_string(index=False))

        return periods_df

    @staticmethod
    def print_summary(rebalancing_dates_monthly, rebalancing_dates_weekly):
        print("=" * 60)
        print("REBALANCING SCHEDULE COMPARISON")
        print("=" * 60)
        print(f"\nMonthly dates: {len(rebalancing_dates_monthly)} (for backtesting)")
        print(f"Weekly dates:  {len(rebalancing_dates_weekly)} (for training)")
        print(f"Data augmentation factor: {len(rebalancing_dates_weekly) / len(rebalancing_dates_monthly):.1f}x")
        print(f"\nFirst 10 weekly dates:")
        for d in rebalancing_dates_weekly[:10]:
            print(f"  {d.strftime('%Y-%m-%d')} ({d.strftime('%A')})")

    def validate(self, rebalancing_dates: pd.DatetimeIndex | pd.Series) -> dict:
        """
        Validate the generated rebalancing dates.
        
        Args:
            rebalancing_dates: The dates to validate (DatetimeIndex or Series)
            
        Returns:
            Dictionary with validation results
        """
        # Ensure we have a DatetimeIndex for consistent attribute access
        if not isinstance(rebalancing_dates, pd.DatetimeIndex):
            rebalancing_dates = pd.DatetimeIndex(pd.to_datetime(rebalancing_dates))
        
        results = {
            "total_dates": len(rebalancing_dates),
            "years_covered": rebalancing_dates.year.nunique(),
            "dates_per_year": {},
            "is_valid": True,
            "issues": [],
        }
        
        # Check dates per year
        for year in sorted(rebalancing_dates.year.unique()):
            year_dates = rebalancing_dates[rebalancing_dates.year == year]
            results["dates_per_year"][year] = len(year_dates)
            
            # Should have 12 months per year (except partial years)
            if len(year_dates) < 10 and year not in [
                rebalancing_dates.year.min(),
                rebalancing_dates.year.max(),
            ]:
                results["issues"].append(f"Year {year} has only {len(year_dates)} dates")
                results["is_valid"] = False
        
        # Check for weekends
        weekends = rebalancing_dates[rebalancing_dates.dayofweek >= 5]
        if len(weekends) > 0:
            results["issues"].append(f"Found {len(weekends)} weekend dates")
            results["is_valid"] = False
        
        # Check for duplicates
        if len(rebalancing_dates) != len(rebalancing_dates.unique()):
            results["issues"].append("Found duplicate dates")
            results["is_valid"] = False
        
        # Check that each date is first of its month among trading dates
        for date in rebalancing_dates:
            month_dates = self.trading_dates[
                (self.trading_dates.year == date.year) & 
                (self.trading_dates.month == date.month)
            ]
            if len(month_dates) > 0 and month_dates.min() != date:
                results["issues"].append(
                    f"{date.strftime('%Y-%m-%d')} is not the first trading day of the month"
                )
                results["is_valid"] = False

        validation = results
        print("=" * 60)
        print("VALIDATION RESULTS")
        print("=" * 60)
        print(f"Total rebalancing dates: {validation['total_dates']}")
        print(f"Years covered: {validation['years_covered']}")
        print(f"Expected: ~{validation['years_covered'] * 12} dates (12 per year)")
        print(f"\nDates per year:")
        for year, count in validation['dates_per_year'].items():
            status = "OK" if count >= 11 else "ERROR"
            print(f"  {year}: {count} months {status}")

        print(f"\nValidation passed: {'  YES' if validation['is_valid'] else '  NO'}")
        if validation['issues']:
            print("Issues found:")
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results

