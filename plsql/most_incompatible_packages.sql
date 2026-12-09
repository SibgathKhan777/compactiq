-- most_incompatible_packages: the packages that fail most often, per error type.
--
-- For each error type (no_wheel, build_error, import_error, ...) it ranks packages by
-- how many tested rows failed with THAT type, then by failure rate, then by name, and
-- returns the top p_limit per type. Successful rows and error_type 'none' never count.
--
--   p_error_type    NULL = every error type, otherwise just that one
--   p_platform_key  NULL = every platform, otherwise only rows for that platform
--   p_limit         rows per error type, clamped to 1..100
--   p_result        OUT cursor: error_type, package, display_name, failures,
--                   total_tests, failure_rate, rank_in_type
--
-- failure_rate = failures of that type / ALL tests of the package (same platform filter),
-- rounded half-up to 4 places.
CREATE OR REPLACE PROCEDURE most_incompatible_packages (
    p_error_type    IN  VARCHAR2 DEFAULT NULL,
    p_platform_key  IN  VARCHAR2 DEFAULT NULL,
    p_limit         IN  NUMBER   DEFAULT 10,
    p_result        OUT SYS_REFCURSOR
) AS
    v_limit NUMBER := LEAST(GREATEST(NVL(p_limit, 10), 1), 100);
BEGIN
    OPEN p_result FOR
        WITH failing AS (
            SELECT error_type,
                   name_canon,
                   MIN(name)  AS display_name,
                   COUNT(*)   AS failures
              FROM packages
             WHERE is_compatible = 0
               AND error_type <> 'none'
               AND (p_error_type   IS NULL OR error_type   = p_error_type)
               AND (p_platform_key IS NULL OR platform_key = p_platform_key)
             GROUP BY error_type, name_canon
        ),
        totals AS (
            SELECT name_canon, COUNT(*) AS total_tests
              FROM packages
             WHERE p_platform_key IS NULL OR platform_key = p_platform_key
             GROUP BY name_canon
        ),
        ranked AS (
            SELECT f.error_type,
                   f.name_canon,
                   f.display_name,
                   f.failures,
                   t.total_tests,
                   ROUND(f.failures / t.total_tests, 4) AS failure_rate,
                   ROW_NUMBER() OVER (
                       PARTITION BY f.error_type
                       ORDER BY f.failures DESC, f.failures / t.total_tests DESC, f.name_canon
                   ) AS rank_in_type
              FROM failing f
              JOIN totals  t ON t.name_canon = f.name_canon
        )
        SELECT error_type,
               name_canon AS package,
               display_name,
               failures,
               total_tests,
               failure_rate,
               rank_in_type
          FROM ranked
         WHERE rank_in_type <= v_limit
         ORDER BY error_type, rank_in_type;
END most_incompatible_packages;
/
