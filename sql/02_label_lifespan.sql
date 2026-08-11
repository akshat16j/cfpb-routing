SELECT "Product",
       MIN(EXTRACT(year FROM TRY_CAST("Date received" AS DATE))) AS first_yr,
       MAX(EXTRACT(year FROM TRY_CAST("Date received" AS DATE))) AS last_yr,
       COUNT(*) AS n
FROM complaints_raw
WHERE "Consumer complaint narrative" IS NOT NULL
  AND TRY_CAST("Date received" AS DATE) IS NOT NULL
GROUP BY 1
HAVING n >= 1000
ORDER BY first_yr, n DESC;