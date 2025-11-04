-- ============================================================================
-- OptionMetrics - Index Dividend Yield Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             idxdvd
-- Date Range:       1996-01-04 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts dividend yield data for securities from the OptionMetrics
-- idxdvd table. The data includes information about dividend yields along with
-- security identifiers and classification information.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    cusip,              -- (cusip) CUSIP Number
    ticker,             -- (ticker) Ticker Symbol
    sic,                -- (sic) SIC Code
    index_flag,         -- (index_flag) Index Flag
    exchange_d,         -- (exchange_d) Exchange Designator
    class,              -- (class) Class Designator
    issue_type,         -- (issue_type) The Type of Security
    industry_group,     -- (industry_group) Industry Group
    secid,              -- (secid) Security ID
    date,               -- (date) Date of the Dividend Yield
    expiration,         -- expiration
    rate                -- (rate) Dividend Yield

FROM optionm.idxdvd

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    date ASC;

