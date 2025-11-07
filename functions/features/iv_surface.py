"""
Extract IV surface features from volsurf data.

Functions:
- filter_volsurf_by_maturity_delta(df_volsurf, maturities, maturity_tolerance, delta_bounds, verbose) → DataFrame
- get_maturity_delta_summary(df_volsurf_filtered) → DataFrame
- calculate_iv_surface_features(df_volsurf, atm_delta_threshold, verbose) → DataFrame
  
Note: Parametric β-fitting approach (fit_iv_surface_daily, extract_beta_factors_timeseries)
      is described in PROJECT_METHODOLOGY.md for future enhancement.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional


def filter_volsurf_by_maturity_delta(
    df_volsurf: pd.DataFrame,
    maturities: Optional[List[int]] = None,
    maturity_tolerance: int = 3,
    delta_bounds: Optional[Tuple[float, float]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Filter volatility surface data for specific maturities and delta range.
    
    This function filters the raw volsurf data to focus on liquid, tradable
    options that are relevant for feature engineering. Default values align
    with the project methodology:
    - Maturities: 30d, 60d, 91d (bracket T_conv = 3 months from parametric model)
    - Delta bounds: -50Δ to +50Δ (liquid range, excludes deep ITM/OTM)
    
    Parameters:
    -----------
    df_volsurf : pd.DataFrame
        Raw volatility surface data from OptionMetrics with columns:
        ['date', 'days', 'delta', 'impl_volatility', 'impl_strike', 
         'impl_premium', 'cp_flag', 'ticker', ...]
    
    maturities : List[int], optional
        Target maturities in days (e.g., [30, 60, 91])
        If None, uses default [30, 60, 91]
    
    maturity_tolerance : int, default=3
        Tolerance window for maturity matching (days)
        Example: maturity=30, tolerance=3 → keeps 27-33 days
    
    delta_bounds : Tuple[float, float], optional
        (min_delta, max_delta) range to keep
        If None, uses default (-50, 50)
        Note: For puts, delta is negative; for calls, positive
    
    verbose : bool, default=True
        If True, prints filtering summary statistics
    
    Returns:
    --------
    pd.DataFrame
        Filtered volatility surface data
    
    Examples:
    ---------
    # Default filtering (30d, 60d, 91d; -50Δ to +50Δ)
    >>> filtered_df = filter_volsurf_by_maturity_delta(volsurf_raw)
    
    # Custom maturities (weekly + monthly)
    >>> filtered_df = filter_volsurf_by_maturity_delta(
    ...     volsurf_raw, 
    ...     maturities=[7, 30, 60],
    ...     maturity_tolerance=2
    ... )
    
    # Wider delta range (for smile fitting)
    >>> filtered_df = filter_volsurf_by_maturity_delta(
    ...     volsurf_raw,
    ...     delta_bounds=(-75, 75)
    ... )
    
    # Only near-ATM options
    >>> filtered_df = filter_volsurf_by_maturity_delta(
    ...     volsurf_raw,
    ...     delta_bounds=(-25, 25)
    ... )
    
    Notes:
    ------
    **Why these defaults?**
    
    1. **Maturities [30, 60, 91]:**
       - Cover the term structure convexity zone (T_conv = 0.25 years ≈ 91 days)
       - Align with monthly rebalancing strategy
       - Liquid exchange-traded tenors (91d = quarterly options)
    
    2. **Delta bounds [-50, +50]:**
       - Tradable range (sufficient market depth)
       - Captures full smile/skew asymmetry
       - Excludes illiquid extremes (|Δ| < 5) and deep ITM (|Δ| > 50)
    
    **Academic Reference:**
    - Filtering standards from Bakshi et al. (1997) and Dumas et al. (1998)
    - See PROJECT_METHODOLOGY.md Section 5 for detailed justification
    """
    # Set defaults
    if maturities is None:
        maturities = [30, 60, 91]  # Default: bracket T_conv (91d = quarterly)
    
    if delta_bounds is None:
        delta_bounds = (-50, 50)  # Default: liquid range
    
    # Validate inputs
    if not isinstance(df_volsurf, pd.DataFrame):
        raise TypeError("df_volsurf must be a pandas DataFrame")
    
    required_cols = ['date', 'days', 'delta', 'impl_volatility']
    missing_cols = [col for col in required_cols if col not in df_volsurf.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if len(delta_bounds) != 2 or delta_bounds[0] >= delta_bounds[1]:
        raise ValueError("delta_bounds must be (min, max) with min < max")
    
    # Store original size for summary
    n_original = len(df_volsurf)
    
    # Filter 1: Maturity windows
    # For each target maturity, keep days within [target - tolerance, target + tolerance]
    maturity_masks = []
    for mat in maturities:
        mask = (df_volsurf['days'] >= mat - maturity_tolerance) & \
               (df_volsurf['days'] <= mat + maturity_tolerance)
        maturity_masks.append(mask)
    
    # Combine with OR logic (keep if matches ANY target maturity)
    maturity_mask = pd.Series(False, index=df_volsurf.index)
    for mask in maturity_masks:
        maturity_mask |= mask
    
    df_filtered = df_volsurf[maturity_mask].copy()
    n_after_maturity = len(df_filtered)
    
    # Filter 2: Delta bounds
    # Note: Put deltas are negative, call deltas are positive
    # delta_bounds=(-50, 50) means: -50 ≤ Δ ≤ +50
    min_delta, max_delta = delta_bounds
    delta_mask = (df_filtered['delta'] >= min_delta) & \
                 (df_filtered['delta'] <= max_delta)
    
    df_filtered = df_filtered[delta_mask].copy()
    n_final = len(df_filtered)
    
    # Filter 3: Remove rows with missing IV (should be rare after OptionMetrics processing)
    df_filtered = df_filtered.dropna(subset=['impl_volatility'])
    n_after_nan = len(df_filtered)
    
    # Print summary if verbose
    if verbose:
        print("\n" + "="*70)
        print("📊 VOLSURF FILTERING SUMMARY")
        print("="*70)
        print(f"Original rows:              {n_original:>12,}")
        print(f"After maturity filter:      {n_after_maturity:>12,} ({n_after_maturity/n_original*100:>5.1f}% retained)")
        print(f"After delta filter:         {n_final:>12,} ({n_final/n_original*100:>5.1f}% retained)")
        print(f"After NaN removal:          {n_after_nan:>12,} ({n_after_nan/n_original*100:>5.1f}% retained)")
        print("="*70)
        print(f"\n✅ Filters Applied:")
        print(f"   Maturities:  {maturities} days (±{maturity_tolerance}d tolerance)")
        print(f"   Delta range: [{min_delta}, {max_delta}]")
        print(f"\n📅 Date Range: {df_filtered['date'].min()} to {df_filtered['date'].max()}")
        print(f"📊 Unique Dates: {df_filtered['date'].nunique():,}")
        print("="*70 + "\n")
    
    return df_filtered


def get_maturity_delta_summary(
    df_volsurf_filtered: pd.DataFrame,
    use_exact_deltas: bool = True
) -> pd.DataFrame:
    """
    Generate summary statistics for filtered volsurf data.
    
    Shows distribution of observations across maturities and delta values.
    Note: OptionMetrics volsurf data provides deltas at 5-delta increments
    (e.g., -50, -45, -40, -35, ..., +45, +50).
    
    Parameters:
    -----------
    df_volsurf_filtered : pd.DataFrame
        Filtered volsurf data (output of filter_volsurf_by_maturity_delta)
    
    use_exact_deltas : bool, default=True
        If True, uses actual delta values (shows 5-delta increments)
        If False, rounds to nearest 10 (groups adjacent deltas for overview)
    
    Returns:
    --------
    pd.DataFrame
        Summary with columns: [maturity_bucket, delta, n_obs, n_dates, mean_iv, std_iv, min_iv, max_iv]
    
    Example:
    --------
    >>> filtered = filter_volsurf_by_maturity_delta(volsurf_raw)
    >>> 
    >>> # See actual delta values (recommended - shows true data structure)
    >>> summary = get_maturity_delta_summary(filtered, use_exact_deltas=True)
    >>> 
    >>> # See aggregated overview (groups deltas for simpler view)
    >>> summary_agg = get_maturity_delta_summary(filtered, use_exact_deltas=False)
    """
    df = df_volsurf_filtered.copy()
    
    # Create maturity buckets (round to nearest 10 for grouping similar days)
    df['maturity_bucket'] = (df['days'] / 10).round() * 10
    
    # Create delta grouping based on parameter
    if use_exact_deltas:
        # Use actual delta values (5-delta increments from OptionMetrics)
        df['delta'] = df['delta']
        group_cols = ['maturity_bucket', 'delta']
    else:
        # Round to nearest 10 for aggregated view
        df['delta_bucket'] = (df['delta'] / 10).round() * 10
        group_cols = ['maturity_bucket', 'delta_bucket']
    
    # Group and summarize
    summary = df.groupby(group_cols).agg(
        n_obs=('impl_volatility', 'count'),
        n_dates=('date', 'nunique'),  # Added: show unique dates per group
        mean_iv=('impl_volatility', 'mean'),
        std_iv=('impl_volatility', 'std'),
        min_iv=('impl_volatility', 'min'),
        max_iv=('impl_volatility', 'max')
    ).reset_index()
    
    # Format for readability
    summary['mean_iv'] = (summary['mean_iv'] * 100).round(2)  # Convert to %
    summary['std_iv'] = (summary['std_iv'] * 100).round(2)
    summary['min_iv'] = (summary['min_iv'] * 100).round(2)
    summary['max_iv'] = (summary['max_iv'] * 100).round(2)
    
    # Sort by maturity then delta
    sort_col = 'delta' if use_exact_deltas else 'delta_bucket'
    summary = summary.sort_values(['maturity_bucket', sort_col])
    
    return summary


def calculate_iv_surface_features(
    df_volsurf: pd.DataFrame,
    atm_delta_threshold: float = 15.0,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Calculate IV surface features (F1-F6) from volsurf data.
    
    This is the SIMPLE OBSERVABLE APPROACH using direct IV lookups at specific
    delta/maturity points. Can be replaced with parametric β-fitting later.
    
    Features computed:
    - F1: iv_atm_30d - ATM 30-day implied volatility
    - F2: iv_term_slope - Term structure slope (91d - 30d)
    - F3: put_skew_25d - Put skew (25Δ put IV - ATM IV)
    - F4: call_skew_25d - Call skew (ATM IV - 25Δ call IV)
    - F5: skew_asymmetry - Asymmetry (put skew - call skew)
    - F6: atm_iv_change_5d - 5-day momentum in ATM IV
    
    Parameters:
    -----------
    df_volsurf : pd.DataFrame
        Volatility surface data with columns: date, days, delta, impl_volatility
        Should be pre-filtered to relevant maturities (30d, 60d, 91d) and deltas
    
    atm_delta_threshold : float, default=15.0
        Maximum absolute delta to consider as "ATM" (e.g., 15 → use ±10Δ, ±15Δ)
        OptionMetrics provides deltas at 5-delta increments, so typical ATM is ±10Δ
    
    verbose : bool, default=True
        If True, prints progress and diagnostic information
    
    Returns:
    --------
    pd.DataFrame
        Daily features with columns: [date, iv_atm_30d, iv_term_slope, put_skew_25d,
                                       call_skew_25d, skew_asymmetry, atm_iv_change_5d]
    
    Notes:
    ------
    **ATM Definition:**
    - No delta=0 exists in OptionMetrics data
    - ATM region defined as |delta| <= atm_delta_threshold
    - Typically uses ±10Δ options (closest to ATM for SPX)
    
    **Delta Sign Convention:**
    - Put deltas: negative (e.g., -25)
    - Call deltas: positive (e.g., +25)
    
    **Future Enhancement:**
    This function can be replaced with parametric β-fitting approach from
    PROJECT_METHODOLOGY.md for more sophisticated surface modeling.
    
    Example:
    --------
    >>> # Load and filter volsurf data
    >>> volsurf_raw = load_and_save_project_data(mode='last')['volsurf']
    >>> volsurf_filtered = filter_volsurf_by_maturity_delta(volsurf_raw)
    >>> 
    >>> # Calculate features
    >>> features = calculate_iv_surface_features(volsurf_filtered)
    >>> print(features.head())
    """
    if verbose:
        print("\n" + "="*70)
        print("🔧 CALCULATING IV SURFACE FEATURES (F1-F6)")
        print("="*70)
    
    # Validate input
    required_cols = ['date', 'days', 'delta', 'impl_volatility']
    missing_cols = [col for col in required_cols if col not in df_volsurf.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Sort by date for momentum calculation
    df = df_volsurf.sort_values('date').copy()
    
    # Get unique dates
    dates = df['date'].unique()
    
    features_list = []
    
    for i, date in enumerate(dates):
        if verbose and i % 10 == 0:
            print(f"Processing date {i+1}/{len(dates)}: {date}")
        
        # Filter data for this date
        day_data = df[df['date'] == date]
        
        # Initialize feature dict
        features = {'date': date}
        
        # =====================================================================
        # F1: ATM 30-day IV
        # =====================================================================
        # Use options closest to ATM (±10Δ or ±15Δ) with 30-day maturity
        atm_30d = day_data[
            (day_data['days'].between(27, 33)) &  # 30d ±3 days
            (day_data['delta'].abs() <= atm_delta_threshold)
        ]
        
        if len(atm_30d) > 0:
            # Average IV across ATM region (puts and calls)
            features['iv_atm_30d'] = atm_30d['impl_volatility'].mean()
        else:
            features['iv_atm_30d'] = np.nan
        
        # =====================================================================
        # F2: Term Structure Slope (91d - 30d)
        # =====================================================================
        # ATM IV for 91-day maturity
        atm_91d = day_data[
            (day_data['days'].between(88, 94)) &  # 91d ±3 days
            (day_data['delta'].abs() <= atm_delta_threshold)
        ]
        
        if len(atm_91d) > 0 and not np.isnan(features['iv_atm_30d']):
            iv_atm_91d = atm_91d['impl_volatility'].mean()
            features['iv_term_slope'] = iv_atm_91d - features['iv_atm_30d']
        else:
            features['iv_term_slope'] = np.nan
        
        # =====================================================================
        # F3: Put Skew (25Δ put IV - ATM IV)
        # =====================================================================
        # -25Δ put (OTM put, delta = -25)
        put_25d = day_data[
            (day_data['days'].between(27, 33)) &  # 30d maturity
            (day_data['delta'].between(-27, -23))  # -25Δ ±2
        ]
        
        if len(put_25d) > 0 and not np.isnan(features['iv_atm_30d']):
            iv_put_25d = put_25d['impl_volatility'].mean()
            features['put_skew_25d'] = iv_put_25d - features['iv_atm_30d']
        else:
            features['put_skew_25d'] = np.nan
        
        # =====================================================================
        # F4: Call Skew (ATM IV - 25Δ call IV)
        # =====================================================================
        # +25Δ call (OTM call, delta = +25)
        call_25d = day_data[
            (day_data['days'].between(27, 33)) &  # 30d maturity
            (day_data['delta'].between(23, 27))  # +25Δ ±2
        ]
        
        if len(call_25d) > 0 and not np.isnan(features['iv_atm_30d']):
            iv_call_25d = call_25d['impl_volatility'].mean()
            features['call_skew_25d'] = features['iv_atm_30d'] - iv_call_25d
        else:
            features['call_skew_25d'] = np.nan
        
        # =====================================================================
        # F5: Skew Asymmetry (put skew - call skew)
        # =====================================================================
        if not np.isnan(features['put_skew_25d']) and not np.isnan(features['call_skew_25d']):
            features['skew_asymmetry'] = features['put_skew_25d'] - features['call_skew_25d']
        else:
            features['skew_asymmetry'] = np.nan
        
        features_list.append(features)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list)
    
    # =========================================================================
    # F6: ATM IV 5-day Momentum (requires time series)
    # =========================================================================
    # Calculate 5-day change in ATM 30d IV
    features_df = features_df.sort_values('date')
    features_df['atm_iv_change_5d'] = features_df['iv_atm_30d'].diff(5)
    
    # Set date as index
    features_df.set_index('date', inplace=True)
    
    if verbose:
        print("\n✅ Feature Calculation Complete!")
        print("="*70)
        print(f"\n📊 Features Summary:")
        print(f"   Total dates: {len(features_df)}")
        print(f"   Date range: {features_df.index.min()} to {features_df.index.max()}")
        print(f"\n   Missing values:")
        for col in features_df.columns:
            n_missing = features_df[col].isna().sum()
            pct_missing = n_missing / len(features_df) * 100
            print(f"      {col:20s}: {n_missing:4d} ({pct_missing:5.1f}%)")
        print("="*70 + "\n")
    
    return features_df