-- Security Prices
-- Date Range: 1996-01-02 to 2023-08-31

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
    date ASC
