-- =====================================================================
-- 02_exposure_counts.sql  |  Who saw what, and how often?
-- Needs the view `experiment_clean` from 01_data_hygiene.sql
-- =====================================================================

-- Q1. GROUP SIZES and share of traffic (feeds the SRM test in Python)
SELECT
    test_group,
    COUNT(*)                                             AS users,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)   AS pct_of_traffic,
    SUM(converted)                                       AS conversions,
    ROUND(100.0 * AVG(converted), 3)                     AS conversion_pct
FROM experiment_clean
GROUP BY test_group;

-- Q2. AD EXPOSURE per group: how heavy is the exposure?
SELECT
    test_group,
    ROUND(AVG(total_ads), 1) AS avg_ads_seen,
    MIN(total_ads)           AS min_ads,
    MAX(total_ads)           AS max_ads
FROM experiment_clean
GROUP BY test_group;

-- Q3. FREQUENCY QUARTILES (Q1 = lightest exposure ... Q4 = heaviest)
--     NTILE(4) splits users into 4 equal-sized buckets by ads seen.
WITH q AS (
    SELECT *, NTILE(4) OVER (ORDER BY total_ads) AS freq_quartile
    FROM experiment_clean
)
SELECT
    freq_quartile,
    MIN(total_ads) AS min_ads,
    MAX(total_ads) AS max_ads,
    COUNT(*)       AS users
FROM q
GROUP BY freq_quartile
ORDER BY freq_quartile;

-- Q4. Is each group spread evenly across the test days?  (sanity check)
SELECT
    test_day,
    SUM(CASE WHEN test_group = 'ad'  THEN 1 ELSE 0 END) AS ad_users,
    SUM(CASE WHEN test_group = 'psa' THEN 1 ELSE 0 END) AS psa_users,
    ROUND(100.0 * SUM(CASE WHEN test_group = 'psa' THEN 1 ELSE 0 END) / COUNT(*), 2) AS psa_share_pct
FROM experiment_clean
GROUP BY test_day
ORDER BY test_day;
