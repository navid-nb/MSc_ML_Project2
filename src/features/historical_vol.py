"""
Calculate realized volatility features (F7-F12).

Functions:
- calculate_realized_vol(df_secprd, window=30) → Series
- calculate_bipower_variation(df_intraday) → Series
- calculate_jump_variation(df_intraday) → Series
- calculate_vol_risk_premium(iv, rv) → Series
- calculate_vol_of_vol(df_secprd) → Series
- calculate_parkinson_vol(df_secprd, window=30) → Series
"""

import numpy as np
import pandas as pd


def calculate_historical_vol_features(secprd: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate 20-day Parkinson volatility from a dataframe.

    Parameters:
    -----------
    secprd : pandas.DataFrame
        Input dataframe with columns: 'date', 'high', 'low' (historical prices with 1D timeframes).

    Returns:
    --------
    pandas.DataFrame
        Dataframe with datetime index and 'parkinson_vol_20d' column
    """
    # Make a copy to avoid modifying original
    df = secprd.copy()

    # Ensure date is datetime
    df["date"] = pd.to_datetime(df["date"])

    # Sort by date to ensure correct rolling calculation
    df = df.sort_values("date")

    # Calculate 20-day Parkinson volatility
    df["parkinson_vol_20d"] = np.sqrt(
        (np.log(df["high"] / df["low"]) ** 2).rolling(window=20).mean()
        / (4 * np.log(2))
    ) * np.sqrt(252 / 20)

    # Create result dataframe
    result = df[["date", "parkinson_vol_20d"]].set_index("date")

    return result
