-- ============================================================================
-- OptionMetrics - Security Prices
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             secprd
-- Date Range:       (date) The Date for this Price Record: 1996-01-02 - 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts daily security price data from the OptionMetrics secprd table.
-- Contains comprehensive daily market data including OHLC prices, volume, returns,
-- adjustment factors, and shares outstanding. Essential for backtesting, performance
-- analysis, risk management, and aligning option data with underlying security prices.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) The Date for this Price Record
    open,               -- (open) Open Price
    high,               -- (high) Ask/High
    low,                -- (low) Bid/Low
    close,              -- (close) Close Price
    volume,             -- (volume) Volume
    return,             -- (return) Return
    cfadj,              -- (cfadj) Cumulative Adjustment Factor
    shrout,             -- (shrout) Shares Outstanding
    cfret               -- (cfret) Cumulative Total Return Factor

FROM optionm.secprd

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

