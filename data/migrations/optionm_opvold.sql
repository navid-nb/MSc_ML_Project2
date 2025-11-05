-- ============================================================================
-- OptionMetrics - Option Volume Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             opvold
-- Date Range:       1996-01-04 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts option volume and open interest data from the OptionMetrics
-- opvold table. This data is crucial for analyzing option liquidity, market activity,
-- and trading patterns.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) Date of this option volume
    cp_flag,            -- (cp_flag) Call/Put Flag
    volume,             -- (volume) Volume
    open_interest       -- (open_interest) Open Interest

FROM optionm.opvold

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )

ORDER BY 
    secid ASC,
    date ASC;

