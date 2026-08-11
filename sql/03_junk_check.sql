SELECT COUNT(*) AS junk_rows
FROM complaints_raw
WHERE "Product" NOT IN (
  SELECT "Product" FROM complaints_raw GROUP BY 1 HAVING COUNT(*) >= 1000
);