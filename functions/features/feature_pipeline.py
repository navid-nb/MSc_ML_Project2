"""
Master pipeline to generate all 19 features.

Functions:
- create_feature_matrix(start_date, end_date, ticker='SPX') → DataFrame
- validate_features(features_df) → bool
- save_features(features_df, filepath) → None
- load_features(filepath) → DataFrame
"""
import pandas as pd
import numpy as np
from typing import List, Tuple
import os


def _truncate_leading_trailing_nans(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """
    Remove leading and trailing rows that contain NaN values stemming from rolling calculations.
    
    Truncates the dataframe from the beginning until the first row with NO NaNs,
    and from the end until the last row with NO NaNs.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe to truncate
    
    Returns:
    --------
    truncated_df: pd.DataFrame
        - Truncated dataframe with no leading/trailing NaN rows
    """
    # Count NaN values per row
    nan_counts = df.isna().sum(axis=1)
    
    # Find rows with zero NaNs (completely filled rows)
    complete_rows_mask = (nan_counts == 0)

    # Calculate rows removed
    num_rows_removed_start = complete_rows_mask.argmax() 
    num_rows_removed_end = complete_rows_mask[::-1].argmax()
    
    # Truncate dataframe to keep only complete rows
    truncated_df = df[complete_rows_mask]
    
    # Report
    print(f"Truncation for leading and trailing NaN values:")
    print(f"  - Original shape: {df.shape}")
    print(f"  - Number of rows removed from start: {num_rows_removed_start}")
    print(f"  - Number of rows removed from end: {num_rows_removed_end}")
    print(f"  - New shape: {truncated_df.shape}")
    
    return truncated_df

def _forward_fill_nans(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Forward fill all NaN values in the dataframe and report what was filled.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with potential NaN values
    
    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]
        - DataFrame with forward-filled values
        - Report DataFrame showing NaN counts before filling, after filling, and filled count per column
    """
    # Count NaNs before filling
    nans_before = df.isna().sum()
    
    # Forward fill the dataframe
    df_filled = df.ffill()
    
    # Count NaNs after filling (in case first rows are still NaN)
    nans_after = df_filled.isna().sum()
    
    # Calculate how many NaNs were filled
    nans_filled = nans_before - nans_after
    
    # Create report dataframe
    report_df = pd.DataFrame({
        'Column': df.columns,
        'NaNs_Before_ffill': nans_before.values,
        'NaNs_After_ffill': nans_after.values,
        'NaNs_Filled_ffill': nans_filled.values
    })
    
    # Print summary
    print("Forward Fill Report:")
    print("=" * 80)
    print(report_df.to_string(index=False))
    print("=" * 80)
    print(f"Total NaNs filled: {nans_filled.sum()}")
    
    if nans_after.sum() > 0:
        print(f"\nWARNING: {nans_after.sum()} NaNs remain after forward fill.")
    
    return df_filled



def create_final_matrix(df_list: List[pd.DataFrame], dir_path: str = None) -> pd.DataFrame:
    """
    Concatenate multiple dataframes with datetime indices on the union of all dates.
    Optionally save each input DataFrame and the final result as parquet files.

    Parameters:
    -----------
    df_list : List[pd.DataFrame]
        List of dataframes to concatenate. Each must have a datetime index.
    dir_path : str, optional
        Directory path where to save the input dataframes and final dataframe (default None).
        If provided, parquet files are saved with filenames df_0.parquet, df_1.parquet, ..., final_df.parquet

    Returns:
    --------
    pd.DataFrame
        Concatenated dataframe with sorted datetime index containing union of all dates.
    """
    # Input validations as before
    if not isinstance(df_list, list):
        raise TypeError("Input must be a list of DataFrames")
    if len(df_list) == 0:
        raise ValueError("Input list cannot be empty")
    for i, df in enumerate(df_list):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Element at index {i} is not a pandas DataFrame")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"DataFrame at index {i} does not have a datetime index. Index type: {type(df.index).__name__}")

    # Concatenate dataframes
    concatenated_df = pd.concat(df_list, axis=1, join='outer', sort=True)
    concatenated_df = concatenated_df.sort_index()

    # Truncate leading and trailing NaNs
    truncated_df = _truncate_leading_trailing_nans(concatenated_df)

    # Forward fill remaining NaNs
    final_matrix= _forward_fill_nans(truncated_df)

    # Save final dataframe if dir_path provided
    if dir_path is not None:
        final_file_path = os.path.join(dir_path, "final_matrix.parquet")
        final_matrix.to_parquet(final_file_path)

    return final_matrix



