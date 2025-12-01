"""
Walk-Forward Validation for XGBoost hedging strategy.

This module implements expanding-window walk-forward validation:
- Train on historical data up to year Y
- Test on year Y+1
- Expand training window and repeat

This prevents look-ahead bias and simulates real-world deployment.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class SplitInfo:
    """Information about a single train/test split."""
    split_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int = 0
    n_test: int = 0


class WalkForwardValidator:
    """
    Creates walk-forward validation splits for time series data.
    
    Uses an expanding training window:
    - Split 1: Train 2010-2017, Test 2018
    - Split 2: Train 2010-2018, Test 2019
    - Split 3: Train 2010-2019, Test 2020
    - etc.
    
    This ensures:
    - No data leakage (test always after train)
    - Realistic simulation (model trained on all available history)
    - Multiple test periods for robust evaluation
    """
    
    def __init__(
        self,
        initial_train_years: int = 8,
        test_years: int = 1,
        expanding: bool = True,
    ):
        """
        Initialize the walk-forward validator.
        
        Args:
            initial_train_years: Number of years for initial training period
            test_years: Number of years per test period
            expanding: If True, training window expands. If False, rolling window.
        """
        self.initial_train_years = initial_train_years
        self.test_years = test_years
        self.expanding = expanding
        self.splits: List[SplitInfo] = []
    
    def create_splits(
        self,
        training_df: pd.DataFrame,
        date_col: str = "date",
        verbose: bool = True,
    ) -> List[SplitInfo]:
        """
        Create walk-forward splits from the training data.
        
        Args:
            training_df: DataFrame with date column and features
            date_col: Name of the date column
            verbose: Whether to print summary
            
        Returns:
            List of SplitInfo objects
        """
        df = training_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        
        # Get date range
        min_date = df[date_col].min()
        max_date = df[date_col].max()
        min_year = min_date.year
        max_year = max_date.year
        
        if verbose:
            print(f"\n{'=' * 60}")
            print("CREATING WALK-FORWARD SPLITS")
            print("=" * 60)
            print(f"Data range: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
            print(f"Initial training period: {self.initial_train_years} years")
            print(f"Test period: {self.test_years} year(s)")
        
        # Calculate first test year
        first_test_year = min_year + self.initial_train_years
        
        if first_test_year > max_year:
            raise ValueError(
                f"Not enough data: need {self.initial_train_years} training years, "
                f"but data only spans {max_year - min_year + 1} years"
            )
        
        # Create splits
        self.splits = []
        split_id = 0
        
        for test_year in range(first_test_year, max_year + 1, self.test_years):
            # Training period
            if self.expanding:
                train_start = pd.Timestamp(f"{min_year}-01-01")
            else:
                train_start = pd.Timestamp(f"{test_year - self.initial_train_years}-01-01")
            
            train_end = pd.Timestamp(f"{test_year - 1}-12-31")
            
            # Test period
            test_start = pd.Timestamp(f"{test_year}-01-01")
            test_end_year = min(test_year + self.test_years - 1, max_year)
            test_end = pd.Timestamp(f"{test_end_year}-12-31")
            
            # Count samples
            train_mask = (df[date_col] >= train_start) & (df[date_col] <= train_end)
            test_mask = (df[date_col] >= test_start) & (df[date_col] <= test_end)
            
            n_train = train_mask.sum()
            n_test = test_mask.sum()
            
            # Skip if no test samples
            if n_test == 0:
                continue
            
            split = SplitInfo(
                split_id=split_id,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                n_train=n_train,
                n_test=n_test,
            )
            self.splits.append(split)
            split_id += 1
        
        if verbose:
            self._print_summary()
        
        return self.splits
    
    def _print_summary(self) -> None:
        """Print summary of splits."""
        print(f"\nCreated {len(self.splits)} splits:")
        print("-" * 70)
        print(f"{'Split':<6} {'Train Period':<25} {'Test Period':<25} {'N_train':<8} {'N_test':<8}")
        print("-" * 70)
        
        for split in self.splits:
            train_period = f"{split.train_start.strftime('%Y-%m-%d')} to {split.train_end.strftime('%Y-%m-%d')}"
            test_period = f"{split.test_start.strftime('%Y-%m-%d')} to {split.test_end.strftime('%Y-%m-%d')}"
            print(f"{split.split_id:<6} {train_period:<25} {test_period:<25} {split.n_train:<8} {split.n_test:<8}")
        
        total_train = sum(s.n_train for s in self.splits)
        total_test = sum(s.n_test for s in self.splits)
        print("-" * 70)
        print(f"Total test samples: {total_test}")
    
    def get_split_data(
        self,
        training_df: pd.DataFrame,
        split: SplitInfo,
        feature_cols: List[str],
        target_col: str = "w_opt",
        date_col: str = "date",
    ) -> Dict:
        """
        Get train/test data for a specific split.
        
        Args:
            training_df: Complete training DataFrame
            split: SplitInfo object
            feature_cols: List of feature column names
            target_col: Name of target column
            date_col: Name of date column
            
        Returns:
            Dictionary with X_train, y_train, X_test, y_test, dates
        """
        df = training_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Create masks
        train_mask = (df[date_col] >= split.train_start) & (df[date_col] <= split.train_end)
        test_mask = (df[date_col] >= split.test_start) & (df[date_col] <= split.test_end)
        
        train_df = df[train_mask]
        test_df = df[test_mask]
        
        return {
            "X_train": train_df[feature_cols].values,
            "y_train": train_df[target_col].values,
            "X_test": test_df[feature_cols].values,
            "y_test": test_df[target_col].values,
            "dates_train": train_df[date_col].values,
            "dates_test": test_df[date_col].values,
            "split_info": split,
        }
    
    def validate(self) -> dict:
        """
        Validate the splits for data leakage and consistency.
        
        Returns:
            Dictionary with validation results
        """
        results = {
            "n_splits": len(self.splits),
            "is_valid": True,
            "issues": [],
        }
        
        if len(self.splits) == 0:
            results["issues"].append("No splits created")
            results["is_valid"] = False
            return results
        
        for i, split in enumerate(self.splits):
            # Check train ends before test starts
            if split.train_end >= split.test_start:
                results["issues"].append(
                    f"Split {i}: Training ends after test starts (data leakage!)"
                )
                results["is_valid"] = False
            
            # Check we have samples
            if split.n_train == 0:
                results["issues"].append(f"Split {i}: No training samples")
                results["is_valid"] = False
            
            if split.n_test == 0:
                results["issues"].append(f"Split {i}: No test samples")
                results["is_valid"] = False
        
        # Check splits are in order
        for i in range(1, len(self.splits)):
            if self.splits[i].test_start <= self.splits[i-1].test_start:
                results["issues"].append(
                    f"Splits {i-1} and {i}: Test periods not in chronological order"
                )

        validation = results
        print(f"\nValidation: {'  PASSED' if validation['is_valid'] else '  FAILED'}")
        if validation['issues']:
            for issue in validation['issues']:
                print(f"  - {issue}")

        return results
    
    def get_all_test_dates(self) -> pd.DatetimeIndex:
        """Get all test dates across all splits."""
        all_dates = []
        for split in self.splits:
            # This gives the range, actual dates come from the data
            pass
        return pd.DatetimeIndex(all_dates)

