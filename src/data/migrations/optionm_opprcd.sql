-- Option Prices Data (YEARLY TABLES: opprcd1996-opprcd2023)
-- Date Range: 1996-01-04 to 2023-08-31

SELECT
    secid,              -- (secid) Security ID
    optionid,           -- (optionid) Option Contract ID
    date,               -- (date) The Date of this Price
    exdate,             -- (exdate) Expiration Date of the Option
    cp_flag,            -- (cp_flag) C=Call, P=Put
    strike_price,       -- (strike_price) Strike Price of the Option Times 1000
    delta,              -- (delta) Delta of the Option
    gamma,              -- (gamma) Gamma of the Option
    vega,               -- (vega) Vega/Kappa of the Option
    theta,              -- (theta) Theta of the Option
    best_bid,           -- (best_bid) Highest Closing Bid Across All Exchanges
    best_offer,         -- (best_offer) Lowest Closing Ask Across All Exchanges
    volume,             -- (volume) Volume
    contract_size,      -- (contract_size) Contract Size
    open_interest,      -- (open_interest) Open Interest
    impl_volatility     -- (impl_volatility) Implied Volatility

FROM {table_name}

WHERE 
    date >= '{start_date}'
    AND date <= '{end_date}'
    AND secid IN (
        SELECT secid FROM optionm.secnmd 
        WHERE ticker = '{ticker}' AND effect_date <= '{end_date}'
    )
    AND delta IS NOT NULL
    AND gamma IS NOT NULL
    AND vega IS NOT NULL
    AND theta IS NOT NULL
    AND impl_volatility IS NOT NULL
