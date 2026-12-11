-- =====================================================================
-- 03_conversion_aggregations.sql  |  Conversion by time & exposure
-- Needs the view `experiment_clean` from 01_data_hygiene.sql
-- Pattern used everywhere: conditional AVG per group, then lift = ad - psa
-- =====================================================================

-- Q1. DAILY conversion + lift (novelty-effect raw material)
SELECT
    test_day,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'psa' THEN converted END), 3) AS psa_conv_pct,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'ad'  THEN converted END), 3) AS ad_conv_pct,
    ROUND(100.0 * (AVG(CASE WHEN test_group = 'ad'  THEN converted END)
                 - AVG(CASE WHEN test_group = 'psa' THEN converted END)), 3) AS lift_pp
FROM experiment_clean
GROUP BY test_day
ORDER BY test_day;

-- Q2. CUMULATIVE conversion by day (running totals with a window function)
WITH daily AS (
    SELECT
        test_day,
        SUM(CASE WHEN test_group = 'ad'  THEN converted ELSE 0 END) AS ad_conv,
        SUM(CASE WHEN test_group = 'ad'  THEN 1 ELSE 0 END)         AS ad_n,
        SUM(CASE WHEN test_group = 'psa' THEN converted ELSE 0 END) AS psa_conv,
        SUM(CASE WHEN test_group = 'psa' THEN 1 ELSE 0 END)         AS psa_n
    FROM experiment_clean
    GROUP BY test_day
)
SELECT
    test_day,
    ROUND(100.0 * SUM(psa_conv) OVER w / SUM(psa_n) OVER w, 3) AS cum_psa_conv_pct,
    ROUND(100.0 * SUM(ad_conv)  OVER w / SUM(ad_n)  OVER w, 3) AS cum_ad_conv_pct
FROM daily
WINDOW w AS (ORDER BY test_day ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
ORDER BY test_day;

-- Q3. DAY OF WEEK (the day each user saw the most ads)
SELECT
    most_ads_day,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'psa' THEN converted END), 3) AS psa_conv_pct,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'ad'  THEN converted END), 3) AS ad_conv_pct
FROM experiment_clean
GROUP BY most_ads_day
ORDER BY CASE most_ads_day
    WHEN 'Monday' THEN 1 WHEN 'Tuesday' THEN 2 WHEN 'Wednesday' THEN 3
    WHEN 'Thursday' THEN 4 WHEN 'Friday' THEN 5 WHEN 'Saturday' THEN 6 ELSE 7 END;

-- Q4. PEAK HOUR: top 5 hours by Ad conversion (min 5,000 ad users to avoid noise)
SELECT
    most_ads_hour,
    COUNT(*) AS users,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'ad' THEN converted END), 3) AS ad_conv_pct
FROM experiment_clean
GROUP BY most_ads_hour
HAVING SUM(CASE WHEN test_group = 'ad' THEN 1 ELSE 0 END) >= 5000
ORDER BY ad_conv_pct DESC
LIMIT 5;

-- Q5. AD-FREQUENCY QUARTILES: does seeing more ads change the lift?
WITH q AS (
    SELECT *, NTILE(4) OVER (ORDER BY total_ads) AS freq_quartile
    FROM experiment_clean
)
SELECT
    freq_quartile,
    MIN(total_ads) AS min_ads,
    MAX(total_ads) AS max_ads,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'psa' THEN converted END), 3) AS psa_conv_pct,
    ROUND(100.0 * AVG(CASE WHEN test_group = 'ad'  THEN converted END), 3) AS ad_conv_pct
FROM q
GROUP BY freq_quartile
ORDER BY freq_quartile;
