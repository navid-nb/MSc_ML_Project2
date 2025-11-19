-- VIX (S&P 500 Volatility Index): market's expectation of 30-day forward volatility
-- Date Range: 1986-01-02 to 2025-10-31

SELECT 
    date,           -- Trading date
    vix,            -- CBOE S&P500 Volatility Index - Close
    vixo,           -- CBOE S&P500 Volatility Index - Open
    vixh,           -- CBOE S&P500 Volatility Index - High
    vixl            -- CBOE S&P500 Volatility Index - Low
FROM 
    cboe.cboe
WHERE 
    date >= '{start_date}' 
    AND date <= '{end_date}'
    AND vix IS NOT NULL  -- Filter out rows where VIX is missing
ORDER BY 
    date ASC

