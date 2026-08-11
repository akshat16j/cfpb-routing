SELECT COUNT(*) AS total,
       COUNT(DISTINCT narrative) AS distinct_narratives,
       COUNT(*) - COUNT(DISTINCT narrative) AS exact_dupes
FROM model_base;

-- what the worst offenders look like
SELECT LEFT(narrative, 90) AS snippet, COUNT(*) AS n, COUNT(DISTINCT label) AS labels
FROM model_base GROUP BY narrative
HAVING COUNT(*) > 50 ORDER BY n DESC LIMIT 15;