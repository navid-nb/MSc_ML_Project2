import numpy as np
import pandas as pd


def calculate_market_context_features(
    vix: pd.DataFrame, secprd: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate market context features for modeling tail risk.

    Features computed:
    - vix_level: Current VIX index, realigned to all calendar dates in secprd and vix.
    - spx_return_20d: 20-day rolling cumulative return on SPX, using the "return" column (not price itself).
    - spx_max_drawdown_20d: Rolling 20-day maximum drawdown, using the largest percentage drop from any local peak in each window of closing prices.

    Parameters
    ----------
    vix : pandas.DataFrame
        VIX data with columns ['date', 'vix', ...]
    secprd : pandas.DataFrame
        SPX price data with columns ['secid', 'date', 'open', 'high', 'low', 'close', 'return', ...]

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by all dates present in either input, with the columns:
        - vix_level
        - spx_return_20d
        - spx_max_drawdown_20d
        Each feature is NaN if insufficient data is available for its computation on a given date.
    """

    # Prepare and align indexes
    vix_df = vix.copy()
    vix_df["date"] = pd.to_datetime(vix_df["date"])
    vix_df = vix_df.set_index("date")
    secprd_df = secprd.copy()
    secprd_df["date"] = pd.to_datetime(secprd_df["date"])
    secprd_df = secprd_df.sort_values("date").set_index("date")
    all_dates = secprd_df.index.union(vix_df.index).sort_values()

    # F18: vix_level
    vix_level = vix_df["vix"].reindex(all_dates)

    # F19: spx_return_20d, using the 'return' column
    return_20d = (
        (1 + secprd_df["return"])
        .rolling(window=20)
        .apply(lambda x: x.prod() - 1, raw=True)
    )
    return_20d = return_20d.reindex(all_dates)

    # F20: spx_max_drawdown_30d, compute rolling window max drawdown using close
    def calc_max_dd(x):
        peak = np.maximum.accumulate(x)
        dd = x / peak - 1
        return dd.min()

    max_drawdown_20d = (
        secprd_df["close"].rolling(window=20).apply(calc_max_dd, raw=True)
    )
    max_drawdown_20d = max_drawdown_20d.reindex(all_dates)

    # Output result in the style you want
    result = pd.DataFrame(index=all_dates)
    result["vix_level"] = vix_level
    result["spx_return_20d"] = return_20d
    result["spx_max_drawdown_20d"] = max_drawdown_20d

    return result
