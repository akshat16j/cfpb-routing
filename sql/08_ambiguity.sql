CREATE OR REPLACE TABLE narrative_labels AS
SELECT narrative, COUNT(*) AS n_rows, COUNT(DISTINCT label) AS n_labels
FROM model_base GROUP BY narrative;

SELECT SUM(n_rows)                                            AS total_rows,
       SUM(CASE WHEN n_labels > 1 THEN n_rows ELSE 0 END)     AS ambiguous_rows,
       ROUND(100.0*SUM(CASE WHEN n_labels>1 THEN n_rows ELSE 0 END)/SUM(n_rows),2) AS pct,
       COUNT(*) FILTER (WHERE n_labels > 1)                   AS ambiguous_narratives
FROM narrative_labels;