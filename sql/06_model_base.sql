CREATE OR REPLACE TABLE model_base AS
SELECT
    "Complaint ID"                          AS complaint_id,
    TRY_CAST("Date received" AS DATE)       AS received_at,
    "Product"                               AS label,
    "Consumer complaint narrative"          AS narrative,
    "Company"                               AS company,
    "State"                                 AS state
FROM complaints_raw
WHERE "Consumer complaint narrative" IS NOT NULL
  AND TRY_CAST("Date received" AS DATE)
      BETWEEN DATE '2017-08-01' AND DATE '2023-07-31'
  AND "Product" IN (
      'Credit reporting, credit repair services, or other personal consumer reports',
      'Debt collection', 'Mortgage', 'Credit card or prepaid card',
      'Checking or savings account', 'Student loan',
      'Money transfer, virtual currency, or money service',
      'Vehicle loan or lease', 'Payday loan, title loan, or personal loan',
      'Credit card', 'Prepaid card'
  );

SELECT label, COUNT(*) n, ROUND(100.0*COUNT(*)/SUM(COUNT(*)) OVER (),2) pct
FROM model_base GROUP BY 1 ORDER BY n DESC;

SELECT COUNT(*) AS n_rows, MIN(received_at) from_date, MAX(received_at) to_date FROM model_base;