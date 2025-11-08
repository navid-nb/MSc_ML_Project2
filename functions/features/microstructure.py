"""
Calculate option market microstructure features (F13-F16).

Functions:
- calculate_put_call_volume_ratio(df_opvold) → Series
- calculate_put_call_oi_ratio(df_opvold) → Series
- calculate_atm_put_spread(df_opprcd) → Series
- calculate_otm_put_volume_surge(df_opprcd) → Series
"""

import pandas as pd
import numpy as np

def _calculate_volume_oi_metrics(opvold: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate put/call volume and open interest metrics from options data.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with columns: 'date', 'cp_flag', 'volume', 'open_interest'
        where cp_flag is 'C' for calls and 'P' for puts
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with datetime index and columns:
        - put_call_volume_ratio: put_volume / call_volume
        - put_call_total_volume: put_volume + call_volume
        - put_call_oi_ratio: put_OI / call_OI
        - put_call_total_oi: put_OI + call_OI
    """
    # Make a copy and ensure date is datetime
    df = opvold.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Group by date and cp_flag, summing volume and open_interest
    grouped = df.groupby(['date', 'cp_flag']).agg({
        'volume': 'sum',
        'open_interest': 'sum'
    }).reset_index()
    
    # Pivot to get separate columns for puts and calls
    pivot_vol = grouped.pivot(index='date', columns='cp_flag', values='volume')
    pivot_oi = grouped.pivot(index='date', columns='cp_flag', values='open_interest')
    
    # Calculate metrics
    result = pd.DataFrame(index=pivot_vol.index)
    result['put_call_volume_ratio'] = pivot_vol['P'] / pivot_vol['C']
    result['put_call_total_volume'] = pivot_vol['P'] + pivot_vol['C']
    result['put_call_oi_ratio'] = pivot_oi['P'] / pivot_oi['C']
    result['put_call_total_oi'] = pivot_oi['P'] + pivot_oi['C']
    
    return result

def _calculate_atm_otm_features(opprcd: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate ATM put bid-ask spread and OTM put volume surge from options data.
    
    Parameters:
    -----------
    opprcd : pandas.DataFrame
        Input dataframe with columns: 'date', 'cp_flag', 'delta', 'exdate',
        'best_bid', 'best_offer', 'volume'
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with datetime index and columns:
        - atm_put_bid_ask_spread: (ask - bid) / mid * 100 for ATM puts, NaN if no options
        - otm_put_volume_surge: volume(10Δ put) / MA_20(volume), NaN if no options
    """
    # Make a copy and ensure date is datetime
    df = opprcd.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['exdate'] = pd.to_datetime(df['exdate'])

    # Calculate days to expiration
    df['days_to_expiry'] = (df['exdate'] - df['date']).dt.days

    # Get all unique dates for complete index
    all_dates = pd.DatetimeIndex(df['date'].unique()).sort_values()

    # F15: ATM Put Bid-Ask Spread
    # Filter for ATM puts (delta between -0.55 and -0.45) with ~30 days to expiration(between 20 and 40 days)
    atm_puts = df[
        (df['cp_flag'] == 'P') &
        (df['delta'].between(-0.55, -0.45)) &
        (df['days_to_expiry'].between(20, 40))
    ].copy()
    
    # Calculate mid price and spread percentage
    atm_puts['mid'] = (atm_puts['best_bid'] + atm_puts['best_offer']) / 2
    atm_puts['spread_pct'] = ((atm_puts['best_offer'] - atm_puts['best_bid']) / atm_puts['mid']) * 100
    
    # Daily average spread (NaN if no options exist on that date and delta range)
    atm_spread = atm_puts.groupby('date')['spread_pct'].mean()
    
    # F16: OTM Put Volume Surge
    # Filter for 10-delta OTM puts (delta between -0.15 and -0.05)
    otm_puts = df[
        (df['cp_flag'] == 'P') &
        (df['delta'].between(-0.15, -0.05))
    ].copy()

    # Daily volume of 10Δ OTM puts (NaN if no options exist on that delta range)
    # Replace 0 volume with NaN (no trading = missing data)
    otm_volume = otm_puts.groupby('date')['volume'].sum().replace(0, np.nan)
    
    # Calculate 20-day moving average
    otm_volume_ma20 = otm_volume.rolling(window=20).mean()
    
    # Surge ratio: current volume / 20-day average (NaN propagates naturally)
    otm_surge = otm_volume / otm_volume_ma20
    
    # Create result dataframe with complete date index
    result = pd.DataFrame(index=all_dates)
    result['atm_put_bid_ask_spread'] = atm_spread
    result['otm_put_volume_surge'] = otm_surge
    
    return result

def calculate_microstructure_features(opprcd: pd.DataFrame, opvold: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all option market microstructure features.
    
    Parameters:
    -----------
    opprcd : pandas.DataFrame
        Options price data with columns: 'date', 'cp_flag', 'delta', 'exdate',
        'best_bid', 'best_offer', 'volume'
    opvold : pandas.DataFrame
        Options volume/OI data with columns: 'date', 'cp_flag', 'volume', 'open_interest'
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with datetime index and columns:
        - put_call_volume_ratio (F13)
        - put_call_oi_ratio (F14)
        - atm_put_bid_ask_spread (F15)
        - otm_put_volume_surge (F16)
    """
    # Calculate volume/OI metrics from opvold
    vol_oi_features = _calculate_volume_oi_metrics(opvold)
    
    # Calculate ATM/OTM features from opprcd
    atm_otm_features = _calculate_atm_otm_features(opprcd)
    
    # Merge all features on date index
    result = vol_oi_features.join(atm_otm_features, how='outer')
    
    return result