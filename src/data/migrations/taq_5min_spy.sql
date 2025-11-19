-- TAQ 5-minute candles for SPY (Aggregated per day)

SELECT
    '{date}'::date AS date,
    (EXTRACT(HOUR FROM time_m)::int * 60 + EXTRACT(MINUTE FROM time_m)::int) / 5 * 5 AS minute_of_day,
    (ARRAY_AGG(price ORDER BY time_m ASC))[1] AS open,
    MAX(price) AS high,
    MIN(price) AS low,
    (ARRAY_AGG(price ORDER BY time_m DESC))[1] AS close,
    SUM(size) AS volume,
    COUNT(*) AS trades
FROM {table_name}
WHERE
    sym_root = '{ticker}'
    AND time_m::time >= '09:30:00'
    AND time_m::time < '16:00:00'
    AND price > 0
    AND size > 0
    AND tr_corr = '00'
    AND (ex = 'N' OR ex = 'T' OR ex = 'Q' OR ex = 'A')
GROUP BY 1, 2
ORDER BY 2 ASC;
