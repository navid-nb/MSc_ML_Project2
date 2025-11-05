-- ============================================================================
-- OptionMetrics - Volatility Surface Data (YEARLY TABLES: vsurfd1996-vsurfd2023)
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             vsurfd (split by year: vsurfd1996, vsurfd1997, ..., vsurfd2023)
-- Date Range:       1996-01-04 - 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts volatility surface data from the OptionMetrics vsurfd tables.
-- The volatility surface contains interpolated implied volatility across different
-- deltas and maturities, essential for analyzing volatility smile/skew, term structure,
-- and for sophisticated options pricing and trading strategies.
--
-- NOTE: OptionMetrics splits this large table by year (vsurfd1996, vsurfd1997, etc.)
-- The Python data loader will automatically generate UNION ALL queries for the date range.
-- This template will be used to query each yearly table.
-- 
-- Parameters:
--   {table_name}  - Will be replaced with optionm.vsurfd[YEAR] by data loader
--   {start_date}  - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}    - End date for filtering (format: YYYY-MM-DD)
--   {ticker}      - Ticker symbol for filtering (e.g., 'SPX')
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID (use to join with secnmd for ticker)
    date,               -- (date) Date of this volatility surface
    days,               -- (days) Days to Expiration
    delta,              -- (delta) Delta
    impl_volatility,    -- (impl_volatility) Interpolated Implied Volatility
    impl_strike,        -- (impl_strike) Implied Strike Price
    impl_premium,       -- (impl_premium) Implied Premium
    dispersion,         -- (dispersion) Dispersion
    cp_flag             -- (cp_flag) Call/Put Flag

FROM {table_name}

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )

