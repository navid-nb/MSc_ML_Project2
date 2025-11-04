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
    date,               -- (date) Date of this option volume
    cusip,              -- (cusip) CUSIP
    ticker,             -- (ticker) Ticker
    sic,                -- (sic) SIC
    index_flag,         -- (index_flag) Index Flag
    exchange_d,         -- (exchange_d) Exchange Designator
    class,              -- (class) Class Designator
    issue_type,         -- (issue_type) Issue Type
    industry_group,     -- (industry_group) Industry Group
    cp_flag,            -- (cp_flag) Call/Put Flag
    volume,             -- (volume) Volume
    open_interest       -- (open_interest) Open Interest

FROM optionm.opvold

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    date ASC;

