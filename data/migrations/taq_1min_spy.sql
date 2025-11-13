-- TAQ 1-minute candles for SPY
-- Template for daily table: {table_name}
SELECT 
    '{date}'::date AS date,
    EXTRACT(HOUR FROM time_m::time) * 60 + 
    EXTRACT(MINUTE FROM time_m::time) AS minute_of_day,
    time_m,
    price,
    size
FROM {table_name}
WHERE sym_root = '{ticker}'
    AND price > 0
    AND size > 0
    AND tr_corr = '00'
    AND (ex = 'N' OR ex = 'T' OR ex = 'Q' OR ex = 'A')
