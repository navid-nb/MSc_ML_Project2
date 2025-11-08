-- ============================================================================
-- OptionMetrics - Forward Price Data (YEARLY TABLES: fwdprd1996-fwdprd2023)
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             fwdprd (split by year: fwdprd1996, fwdprd1997, ..., fwdprd2023)
-- Date Range:       1996-01-04 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts forward price data from the OptionMetrics fwdprd tables.
-- Forward prices are crucial for options pricing and represent the expected
-- future price of the underlying security at the option's expiration date.
--
-- NOTE: OptionMetrics splits this table by year (fwdprd1996, fwdprd1997, etc.)
-- The Python data loader will automatically generate UNION ALL queries for the date range.
-- This template will be used to query each yearly table.
-- 
-- Parameters:
--   {table_name}  - Will be replaced with optionm.fwdprd[YEAR] by data loader
--   {start_date}  - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}    - End date for filtering (format: YYYY-MM-DD)
--   {ticker}      - Ticker symbol for filtering (e.g., 'SPX')
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) The Date for this price record
    expiration,         -- (expiration) The expiration date of the option
    amsettlement,       -- (amsettlement) AM Settlement Flag
    forwardprice        -- (forwardprice) Forward Price (multiplied by 1000 like strikes)

FROM {table_name}

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )


