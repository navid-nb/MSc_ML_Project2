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