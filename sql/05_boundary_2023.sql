SELECT DATE_TRUNC('month', TRY_CAST("Date received" AS DATE)) AS mth,
       "Product", COUNT(*) AS n
FROM complaints_raw
WHERE "Consumer complaint narrative" IS NOT NULL
  AND "Product" IN ('Credit reporting, credit repair services, or other personal consumer reports',
                    'Credit reporting or other personal consumer reports',
                    'Payday loan, title loan, or personal loan',
                    'Payday loan, title loan, personal loan, or advance loan')
  AND TRY_CAST("Date received" AS DATE) BETWEEN DATE '2023-01-01' AND DATE '2023-12-31'
GROUP BY 1,2 ORDER BY 1,2;