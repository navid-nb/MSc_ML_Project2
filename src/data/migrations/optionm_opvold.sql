-- Option Volume Data
-- Date Range: 1996-01-04 to 2023-08-31

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) Date 
    cp_flag,            -- (cp_flag) Call/Put Flag
    volume,             -- (volume) Volume (sum of all trades for that cp_flag on that date)
    open_interest       -- (open_interest) Open Interest (sum of all open interest for that cp_flag on that date)

FROM optionm.opvold

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )
    And cp_flag IN ('C', 'P')

ORDER BY 
    secid ASC,
    date ASC
