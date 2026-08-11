SELECT DATE_TRUNC('month', TRY_CAST("Date received" AS DATE)) AS mth,
       "Product", COUNT(*) AS n
FROM complaints_raw
WHERE "Consumer complaint narrative" IS NOT NULL
  AND "Product" IN ('Credit reporting',
                    'Credit reporting, credit repair services, or other personal consumer reports',
                    'Bank account or service', 'Checking or savings account')
  AND TRY_CAST("Date received" AS DATE) BETWEEN DATE '2017-01-01' AND DATE '2017-12-31'
GROUP BY 1,2 ORDER BY 1,2;