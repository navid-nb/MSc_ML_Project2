-- Volatility Surface Data (YEARLY TABLES: vsurfd1996-vsurfd2023)
-- Date Range: 1996-01-04 to 2023-08-31

SELECT
    secid,              -- (secid) Security ID (use to join with secnmd for ticker)
    date,               -- (date) Date of this volatility surface
    days,               -- (days) Days to Expiration
    delta,              -- (delta) Delta
    impl_volatility,    -- (impl_volatility) Interpolated Implied Volatility
    impl_strike,        -- (impl_strike) Implied Strike Price
    impl_premium,       -- (impl_premium) Implied Premium
    dispersion,         -- (dispersion) Dispersion
    cp_flag             -- (cp_flag) Call/Put Flag

FROM {table_name}

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )
