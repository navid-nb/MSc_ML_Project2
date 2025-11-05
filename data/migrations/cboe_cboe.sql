-- data/migrations/cboe_cboe.sql
-- CBOE VIX (S&P 500 Volatility Index) Historical Data
-- Description: Daily VIX index values - market's expectation of 30-day forward volatility
-- 
-- Product: cboe_all
-- Library: cboe  
-- File: cboe
-- Date Range: 1986-01-02 - 2025-10-31
-- Last Updated: 2025-11-03
-- 
-- Variables:
--   date : Trading date
--   vix  : CBOE S&P500 Volatility Index - Close (F18: vix_level in our feature set)
--   vixo : CBOE S&P500 Volatility Index - Open
--   vixh : CBOE S&P500 Volatility Index - High
--   vixl : CBOE S&P500 Volatility Index - Low
--
-- Note: This table also contains VXO (S&P100), VXN (NASDAQ), and VXD (DJIA) volatility indices,
--       but we only extract VIX (S&P500) for our project.

SELECT 
    date,           -- Trading date
    vix,            -- VIX closing value (F18: Market-wide implied volatility)
    vixo,           -- VIX opening value (optional, for validation)
    vixh,           -- Intraday high (optional)
    vixl            -- Intraday low (optional)
FROM 
    cboe.cboe
WHERE 
    date >= '{start_date}' 
    AND date <= '{end_date}'
    AND vix IS NOT NULL  -- Filter out rows where VIX is missing
ORDER BY 
    date ASC;

