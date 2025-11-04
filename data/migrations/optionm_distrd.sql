-- ============================================================================
-- OptionMetrics - Dividend Distribution History Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             distrd
-- Date Range:       1900-01-01 - 2029-12-19
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts dividend distribution history from the OptionMetrics distrd table.
-- Contains comprehensive dividend payment information including cash distributions,
-- stock dividends, splits, and other corporate actions. Essential for dividend
-- capture strategies, ex-dividend date analysis, and corporate action adjustments.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--                  Filters on ex_date (Ex-Distribution/Ex-Dividend Date)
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
    seq_num,            -- (seq_num) Sequence Number for Multiple Distributions
    ex_date,            -- (ex_date) Ex-Distribution Date or Ex-Dividend Date
    amount,             -- (amount) Cash Distribution Amount in Dollar
    adj_factor,         -- (adj_factor) Adjustment to the Security's Price
    declare_date,       -- (declare_date) Declaration Date for the Distribution
    payment_date,       -- (payment_date) Payment Date for the Distribution
    link_secid,         -- (link_secid) For M&A, the Security ID for the Acquiring company. Or the Spun-Offs.
    distr_type,         -- (distr_type) Type of Distribution
    frequency,          -- (frequency) Payment Frequency
    currency,           -- (currency) ISO Code of Currency of the Cash Dist.
    approx_flag,        -- (approx_flag) 1-Amount is Approximate.
    cancel_flag,        -- (cancel_flag) 1-Distribution was Canceled.
    liquid_flag         -- (liquid_flag) 1-Distribution Is a Partial or Total Liquidating Distribution.

FROM optionm.distrd

WHERE 
    ex_date >= '{start_date}'
    AND ex_date <= '{end_date}'
    AND ticker LIKE '{ticker}'

ORDER BY 
    ticker ASC,
    ex_date ASC,
    seq_num ASC;

