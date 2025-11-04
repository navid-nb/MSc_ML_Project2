-- ============================================================================
-- OptionMetrics - Exchange Listing History
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             exchgd
-- Date Range:       (effect_date) Effective Date: 1996-01-01 - 2024-01-05
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts exchange listing history from the OptionMetrics exchgd table.
-- Contains information about exchange listing changes, additions, deletions, and
-- status updates for securities over time. Essential for understanding trading venue
-- changes, exchange migrations, and security status history.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--                  Filters on effect_date (Effective Date)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
--   {ticker}     - Ticker symbol for filtering (optional, use '%' for all)
-- ============================================================================

SELECT
    cusip,              -- (cusip) CUSIP
    ticker,             -- (ticker) Ticker
    sic,                -- (sic) SIC
    index_flag,         -- (index_flag) Index Flag
    exchange_d,         -- (exchange_d) Exchange Designator
    class,              -- (class) Class Designator
    issue_type,         -- (issue_type) Issue Type
    industry_group,     -- (industry_group) Industry Group
    seq_num,            -- (seq_num) Sequence Number for Multiple Exchange Changes
    effect_date,        -- (effect_date) Effective Date
    status,             -- (status) Security's Status
    exchange,           -- (exchange) Exchange Added or Delete
    add_del,            -- (add_del) *-Exchange Added. Blank-Exchange Was Deleted
    exch_flag           -- (exch_flag) Primary Exchange for the Issue After the Change

FROM optionm.exchgd

WHERE 
    effect_date >= '{start_date}'
    AND effect_date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    effect_date ASC,
    seq_num ASC;

