-- ============================================================================
-- OptionMetrics - Security Names and Descriptions
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             secnmd
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts security names and descriptions from the OptionMetrics secnmd table.
-- Contains metadata about securities including ticker symbols, company descriptions,
-- classifications, and effective dates. Essential for identifying securities, mapping
-- tickers to CUSIPs, and understanding security characteristics.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--                  Filters on effect_date (Effective Date)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    ticker,             -- (ticker) Ticker
    cusip,              -- (cusip) CUSIP
    sic,                -- (sic) SIC Code
    effect_date,        -- (effect_date) Effective Date
    class,              -- (class) Class Designator
    issue,              -- (issue) Description of the Issue
    issuer              -- (issuer) Description of the Issuing Company

FROM optionm.secnmd

WHERE 
    effect_date >= '{start_date}'
    AND effect_date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    effect_date ASC;

