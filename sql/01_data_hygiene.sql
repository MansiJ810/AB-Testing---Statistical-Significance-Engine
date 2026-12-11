-- =====================================================================
-- 01_data_hygiene.sql  |  Is the raw experiment log trustworthy?
-- Table: experiment_raw(user_id, test_group, converted, total_ads,
--                       most_ads_day, most_ads_hour, test_day)
-- Dialect: SQLite (also valid in Postgres / MySQL 8 with tiny tweaks)
-- =====================================================================

-- Q1. SCHEMA COMPLETENESS: any missing values in any column?
SELECT
    COUNT(*)                                             AS total_rows,
    SUM(CASE WHEN user_id       IS NULL THEN 1 ELSE 0 END) AS null_user_id,
    SUM(CASE WHEN test_group    IS NULL THEN 1 ELSE 0 END) AS null_test_group,
    SUM(CASE WHEN converted     IS NULL THEN 1 ELSE 0 END) AS null_converted,
    SUM(CASE WHEN total_ads     IS NULL THEN 1 ELSE 0 END) AS null_total_ads,
    SUM(CASE WHEN most_ads_day  IS NULL THEN 1 ELSE 0 END) AS null_most_ads_day,
    SUM(CASE WHEN most_ads_hour IS NULL THEN 1 ELSE 0 END) AS null_most_ads_hour
FROM experiment_raw;

-- Q2. ASSIGNMENT UNIQUENESS: one row per user?  (expect 0 duplicates)
SELECT
    COUNT(*)                         AS total_rows,
    COUNT(DISTINCT user_id)          AS distinct_users,
    COUNT(*) - COUNT(DISTINCT user_id) AS duplicate_rows
FROM experiment_raw;

-- Q3. CROSS-CONTAMINATION: users who appear in BOTH Control and Treatment
--     (expect 0 - otherwise the groups are not independent)
SELECT COUNT(*) AS contaminated_users
FROM (
    SELECT user_id
    FROM experiment_raw
    GROUP BY user_id
    HAVING COUNT(DISTINCT test_group) > 1
);

-- Q4. Allowed values only?  (expect exactly 'ad' and 'psa')
SELECT test_group, COUNT(*) AS rows_
FROM experiment_raw
GROUP BY test_group;

-- Q5. CLEAN VIEW used by every later query: de-duplicated, valid rows only.
DROP VIEW IF EXISTS experiment_clean;
CREATE VIEW experiment_clean AS
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY rowid) AS rn
    FROM experiment_raw
    WHERE user_id IS NOT NULL
      AND test_group IN ('ad', 'psa')
      AND converted IS NOT NULL
)
SELECT user_id, test_group, converted, total_ads, most_ads_day, most_ads_hour, test_day
FROM ranked
WHERE rn = 1
  AND user_id NOT IN (               -- drop contaminated users entirely
      SELECT user_id FROM experiment_raw
      GROUP BY user_id HAVING COUNT(DISTINCT test_group) > 1);
