CREATE OR REPLACE TABLE complaints_raw AS
SELECT * FROM read_csv('data/raw/complaints.csv',
    header = true,
    all_varchar = true,
    sample_size = -1,
    store_rejects = true
);

SELECT COUNT(*) AS rows_loaded FROM complaints_raw;
SELECT COUNT(*) AS rows_rejected FROM reject_errors;
SELECT error_type, COUNT(*) AS n FROM reject_errors GROUP BY 1;

SELECT COUNT(*) AS bad_date
FROM complaints_raw
WHERE TRY_CAST("Date received" AS DATE) IS NULL;