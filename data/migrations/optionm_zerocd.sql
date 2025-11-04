-- ============================================================================
-- OptionMetrics - Zero Coupon Yield Curve Data
-- ============================================================================
-- Product:          optionm_all
-- Library:          optionm
-- File:             zerocd
-- Date Range:       1996-01-02 to 2023-08-31
-- Last Updated:     2024-07-15
-- Update Frequency: Annually
-- 
-- Description:
-- This query extracts zero-coupon interest rate data from the OptionMetrics
-- zerocd table. The data contains continuously compounded zero-coupon interest
-- rates for various maturities, representing the risk-free rate term structure.
-- 
-- Parameters:
--   {start_date} - Start date for filtering (format: YYYY-MM-DD)
--   {end_date}   - End date for filtering (format: YYYY-MM-DD)
-- ============================================================================

SELECT
    date,               -- (date) Date of this Zero Curve
    days,               -- (days) Days to Maturity
    rate                -- (rate) Continuously Compounded Zero-Coupon Interest Rate

FROM optionm.zerocd

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'

ORDER BY 
    date ASC,
    days ASC;

