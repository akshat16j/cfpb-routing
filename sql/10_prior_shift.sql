SELECT label,
       ROUND(100.0 * COUNT(*) FILTER (WHERE temporal_split='train')
             / SUM(COUNT(*) FILTER (WHERE temporal_split='train')) OVER (), 2) AS train_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE temporal_split='test')
             / SUM(COUNT(*) FILTER (WHERE temporal_split='test'))  OVER (), 2) AS test_pct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE temporal_split='test')
             / SUM(COUNT(*) FILTER (WHERE temporal_split='test'))  OVER ()
           - 100.0 * COUNT(*) FILTER (WHERE temporal_split='train')
             / SUM(COUNT(*) FILTER (WHERE temporal_split='train')) OVER (), 2) AS shift_pp
FROM model_split GROUP BY 1 ORDER BY ABS(shift_pp) DESC;