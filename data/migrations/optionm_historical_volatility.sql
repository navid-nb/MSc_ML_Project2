-- ============================================================================
-- OptionMetrics - Historical Volatility Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             historical_volatility
-- Date Range:       1996-01-04 - 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts historical volatility data from the OptionMetrics historical_volatility
-- table. Historical volatility represents the realized volatility calculated from
-- historical price movements and is essential for options pricing, risk management,
-- and volatility analysis.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    date,               -- (date) Date of this volatility calculation
    cusip,              -- (cusip) CUSIP
    ticker,             -- (ticker) Ticker
    sic,                -- (sic) SIC
    index_flag,         -- (index_flag) Index Flag
    exchange_d,         -- (exchange_d) Exchange Designator
    class,              -- (class) Class Designator
    issue_type,         -- (issue_type) Issue Type
    industry_group,     -- (industry_group) Industry Group
    days,               -- (days) Days
    volatility          -- (volatility) Calculated Realized Volatility

FROM optionm.historical_volatility

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    date ASC,
    days ASC;

