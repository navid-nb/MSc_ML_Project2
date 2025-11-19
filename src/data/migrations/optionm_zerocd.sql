-- Zero Coupon Yield Curve Data
-- Date Range: 1996-01-02 to 2023-08-31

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
    days ASC
