"""
Extract β₁-β₅ factors from IV surface using parametric model.

Functions:
- fit_iv_surface_daily(df_volsurf, date, prev_betas) → array[5]
- extract_beta_factors_timeseries(df_volsurf) → DataFrame
- calculate_atm_iv_30d(df_volsurf) → Series
"""