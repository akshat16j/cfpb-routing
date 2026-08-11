-- how many rows actually have narrative text?
SELECT COUNT(*) AS total,
       COUNT("Consumer complaint narrative") AS with_narrative,
       ROUND(100.0 * COUNT("Consumer complaint narrative") / COUNT(*), 1) AS pct
FROM read_csv_auto('data/raw/complaints.csv', ignore_errors=true);

-- class distribution
SELECT "Product", COUNT(*) AS n
FROM read_csv_auto('data/raw/complaints.csv', ignore_errors=true)
WHERE "Consumer complaint narrative" IS NOT NULL
GROUP BY 1 ORDER BY n DESC;

-- THE ONE THAT MATTERS: class distribution BY YEAR
SELECT EXTRACT(year FROM "Date received"::DATE) AS yr,
       "Product", COUNT(*) AS n
FROM read_csv_auto('data/raw/complaints.csv', ignore_errors=true)
WHERE "Consumer complaint narrative" IS NOT NULL
GROUP BY 1,2 ORDER BY 1, n DESC;