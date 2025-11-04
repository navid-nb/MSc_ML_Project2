-- ============================================================================
-- OptionMetrics - Forward Price Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             forward_price
-- Date Range:       1996-01-04 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts forward price data from the OptionMetrics forward_price table.
-- Forward prices are crucial for options pricing and represent the expected
-- future price of the underlying security at the option's expiration date.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) The Date for this price record
    expiration,         -- (expiration) The expiration date of the option
    amsettlement,       -- (amsettlement) AM Settlement Flag
    forwardprice,       -- (forwardprice) Forward Price
    div_convention,     -- (div_convention) Method of Incorporating Dividends Into the Option Calculations
    exercise_style,     -- (exercise_style) (A)merican, (E)uropean, or ?
    am_set_flag,        -- (am_set_flag) AM Settlement Flag
    cusip,              -- (cusip) CUSIP Number
    ticker,             -- (ticker) Ticker Symbol
    sic,                -- (sic) SIC Code
    index_flag,         -- (index_flag) Index Flag
    exchange_d,         -- (exchange_d) Exchange Designator
    class,              -- (class) Class Designator
    issue_type,         -- (issue_type) The Type of Security
    industry_group,     -- (industry_group) Industry Group
    issuer              -- (issuer) Description of the Issuing Company

FROM optionm.forward_price

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    date ASC,
    expiration ASC;

