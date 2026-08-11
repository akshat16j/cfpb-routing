CREATE OR REPLACE TABLE model_dedup AS
WITH unambiguous AS (SELECT narrative FROM narrative_labels WHERE n_labels = 1),
ranked AS (
    SELECT m.*, ROW_NUMBER() OVER (PARTITION BY m.narrative ORDER BY m.received_at) AS rn
    FROM model_base m JOIN unambiguous USING (narrative)
)
SELECT complaint_id, received_at, label, narrative, company, state
FROM ranked WHERE rn = 1;

CREATE OR REPLACE TABLE model_sample AS
SELECT * FROM model_dedup USING SAMPLE reservoir(80000 ROWS) REPEATABLE (42);

CREATE OR REPLACE TABLE model_split AS
SELECT *,
    CASE WHEN received_at >= DATE '2022-08-01' THEN 'test' ELSE 'train' END AS temporal_split,
    CASE WHEN NTILE(5) OVER (PARTITION BY label ORDER BY hash(complaint_id)) = 1
         THEN 'test' ELSE 'train' END AS random_split
FROM model_sample;

-- verify
SELECT temporal_split, COUNT(*) n, MIN(received_at) lo, MAX(received_at) hi
FROM model_split GROUP BY 1;

SELECT label,
       COUNT(*) FILTER (WHERE random_split='train')   AS rnd_train,
       COUNT(*) FILTER (WHERE random_split='test')    AS rnd_test,
       COUNT(*) FILTER (WHERE temporal_split='train') AS tmp_train,
       COUNT(*) FILTER (WHERE temporal_split='test')  AS tmp_test
FROM model_split GROUP BY 1 ORDER BY COUNT(*) DESC;