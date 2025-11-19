-- Forward Price Data (YEARLY TABLES: fwdprd1996-fwdprd2023)
-- Date Range: 1996-01-04 to 2023-08-31

SELECT
    secid,              -- (secid) Security ID
    date,               -- (date) The Date for this price record
    expiration,         -- (expiration) The expiration date of the option
    amsettlement,       -- (amsettlement) AM Settlement Flag
    forwardprice        -- (forwardprice) Forward Price (multiplied by 1000 like strikes)

FROM {table_name}

WHERE
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )
