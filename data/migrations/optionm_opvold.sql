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
-- opvold table. The outputted volume and open interest columns are the total amount for calls/puts/both on that date.
-- This data is crucial for analyzing option liquidity, market activity,
-- and trading patterns.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) Date 
    cp_flag,            -- (cp_flag) Call/Put Flag
    volume,             -- (volume) Volume (sum of all trades for that cp_flag on that date)
    open_interest       -- (open_interest) Open Interest (sum of all open interest for that cp_flag on that date)

FROM optionm.opvold

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )
    -- Filter for Calls and Puts (when cp_flag = None it indicates total of both)
    -- which we can calculate by summing calls and puts if needed.
    And cp_flag IN ('C', 'P')  

ORDER BY 
    secid ASC,
    date ASC;

