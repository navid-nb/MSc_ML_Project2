-- ============================================================================
-- OptionMetrics - Option Prices Data (YEARLY TABLES: opprcd1996-opprcd2023)
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             opprcd (split by year: opprcd1996, opprcd1997, ..., opprcd2023)
-- Date Range:       1996-01-04 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts individual option contract prices and Greeks from the
-- OptionMetrics opprcd tables. This is the most comprehensive dataset containing
-- all traded option contracts with their prices, Greeks, volume, open interest,
-- and contract specifications. Essential for building and backtesting option
-- strategies, analyzing specific strikes, and detailed options market analysis.
--
-- NOTE: OptionMetrics splits this LARGE table by year (opprcd1996, opprcd1997, etc.)
-- The Python data loader will automatically generate UNION ALL queries for the date range.
-- This template will be used to query each yearly table.
-- 
-- Parameters:
--   {table_name}  - Will be replaced with optionm.opprcd[YEAR] by data loader
--   {start_date}  - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}    - End date for filtering (format: YYYY-MM-DD)
--   {ticker}      - Ticker symbol for filtering (e.g., 'SPX')
-- ============================================================================

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) The Date of this Price
    symbol,             -- (symbol) Option Symbol
    symbol_flag,        -- (symbol_flag) 0=Old option notation 1=New OSI symbol
    exdate,             -- (exdate) Expiration Date of the Option
    last_date,          -- (last_date) Date on Which the Option Last Traded
    cp_flag,            -- (cp_flag) C=Call, P=Put
    strike_price,       -- (strike_price) Strike Price of the Option Times 1000
    best_bid,           -- (best_bid) Highest Closing Bid Across All Exchanges
    best_offer,         -- (best_offer) Lowest Closing Ask Across All Exchanges
    volume,             -- (volume) Volume
    open_interest,      -- (open_interest) Open Interest for the Option
    impl_volatility,    -- (impl_volatility) Implied Volatility of the Option
    delta,              -- (delta) Delta of the Option
    gamma,              -- (gamma) Gamma of the Option
    vega,               -- (vega) Vega/Kappa of the Option
    theta,              -- (theta) Theta of the Option
    optionid,           -- (optionid) Unique ID for the Option Contract
    cfadj,              -- (cfadj) Cumulative Adjustment Factor
    am_settlement,      -- am_settlement
    contract_size,      -- contract_size
    ss_flag,            -- (ss_flag) Settlement Flag: 0=Standard, 1=Non-std, E=Non-std Exp. Date
    forward_price,      -- forward_price
    expiry_indicator,   -- expiry_indicator
    root,               -- (root) Root of the Option Symbol
    suffix              -- (suffix) Suffix of the Option Symbol

FROM {table_name}

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )

