"""
Data validation and sanity checks.

Functions:
- validate_feature_matrix(features_df) → (is_valid, error_messages)
- check_missing_values(df, max_missing_pct=0.05) → bool
- check_feature_correlations(features_df) → correlation_matrix
- validate_date_range(df, expected_start, expected_end) → bool
"""