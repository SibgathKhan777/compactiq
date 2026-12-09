-- promote_observations: moves trustworthy crowd observations into PACKAGES.
-- This is the database version of promote_observations.py and applies its gates in the
-- same order. A row failing a gate gets OBSERVATIONS.skip_reason and stays unpromoted.
--
--   1. platform_key IS NULL                  (os, arch) never mapped to a trained platform
--   2. device rate-limited                   the device sent more than p_velocity_max
--                                            observations in the last p_velocity_window_secs
--                                            (counted over ALL its rows, promoted or not)
--   3. live PyPI check missing or negative   live_exists must be 1
--   4. outcome 'success' with no wheel/sdist live_build_available must be 1
--   5. trust: device reputation >= p_reputation_threshold, OR at least p_min_devices
--      distinct, non-rate-limited devices reported the same outcome for the same
--      (name, version, python, platform)
--
-- The two PyPI columns (live_exists, live_build_available) are NOT filled here: a database
-- should not call the internet, so db.corroborate_observations() fills them first and
-- db.promote_observations() does both steps in order.
--
-- Differences from the Python version, on purpose:
--   * agreement groups use the canonical (PEP 503) name, so "Requests" and "requests" corroborate
--   * a 'fail' report whose error_type is 'none' or unrecognised is stored as 'unknown_error'
--     (the Python version stored a failure with error_type 'none' as a COMPATIBLE row)
--   * it is one transaction: a failure rolls everything back, so no data.json-style backup
--     is needed
--
-- Reputation is read before any row is promoted, so promoting a device's first rows cannot
-- make its later rows in the same run trusted. Each promoted row adds p_reputation_increment.
--
--   p_dry_run   1 = compute the counts, then roll everything back (nothing is written)
--   p_promoted  OUT rows promoted
--   p_skipped   OUT unpromoted rows left behind
--
-- A real run COMMITs, so call it on a connection with no other pending work.
CREATE OR REPLACE PROCEDURE promote_observations (
    p_reputation_threshold  IN  NUMBER DEFAULT 3,
    p_min_devices           IN  NUMBER DEFAULT 2,
    p_velocity_window_secs  IN  NUMBER DEFAULT 3600,
    p_velocity_max          IN  NUMBER DEFAULT 10,
    p_reputation_increment  IN  NUMBER DEFAULT 1,
    p_dry_run               IN  NUMBER DEFAULT 0,
    p_promoted              OUT NUMBER,
    p_skipped               OUT NUMBER
) AS
    v_now    TIMESTAMP := SYS_EXTRACT_UTC(SYSTIMESTAMP);
    v_since  TIMESTAMP := v_now - NUMTODSINTERVAL(p_velocity_window_secs, 'SECOND');
BEGIN
    SAVEPOINT before_promotion;

    UPDATE observations
       SET skip_reason = NULL
     WHERE promoted = 0 AND skip_reason IS NOT NULL;

    -- gate 1: unresolved platform
    UPDATE observations
       SET skip_reason = 'platform_key unresolved (unknown os/arch combo)'
     WHERE promoted = 0 AND skip_reason IS NULL
       AND platform_key IS NULL;

    -- gate 2: velocity
    UPDATE observations
       SET skip_reason = 'device rate-limited (velocity check): more than ' || p_velocity_max
                         || ' observations in the last ' || p_velocity_window_secs || 's'
     WHERE promoted = 0 AND skip_reason IS NULL
       AND device_id_hash IN (
            SELECT v.device_id_hash
              FROM observations v
             WHERE v.received_at BETWEEN v_since AND v_now
             GROUP BY v.device_id_hash
            HAVING COUNT(*) > p_velocity_max);

    -- gate 3: PyPI must confirm the package version exists
    UPDATE observations
       SET skip_reason = 'live PyPI check did not confirm existence'
                         || CASE WHEN live_note IS NOT NULL THEN ': ' || live_note END
     WHERE promoted = 0 AND skip_reason IS NULL
       AND NVL(live_exists, 0) <> 1;

    -- gate 4: a claimed success needs something PyPI could have installed
    UPDATE observations
       SET skip_reason = 'conflicts with live ground truth: PyPI publishes no wheel or sdist for '
                         || platform_key || ', so a claimed success has nothing it could have installed'
     WHERE promoted = 0 AND skip_reason IS NULL
       AND outcome = 'success'
       AND NVL(live_build_available, 0) <> 1;

    -- gate 5: reputation, or independent agreement
    UPDATE observations o
       SET o.skip_reason = 'insufficient trust (reputation below ' || p_reputation_threshold
                           || ' and fewer than ' || p_min_devices || ' independent devices agree)'
     WHERE o.promoted = 0 AND o.skip_reason IS NULL
       AND NVL((SELECT r.score FROM device_reputation r
                 WHERE r.device_id_hash = o.device_id_hash), 0) < p_reputation_threshold
       AND (SELECT COUNT(DISTINCT g.device_id_hash)
              FROM observations g
             WHERE g.promoted = 0
               AND g.platform_key IS NOT NULL
               AND g.name_canon      = o.name_canon
               AND g.version         = o.version
               AND g.python_version  = o.python_version
               AND g.platform_key    = o.platform_key
               AND g.outcome         = o.outcome
               AND g.device_id_hash NOT IN (
                    SELECT v.device_id_hash
                      FROM observations v
                     WHERE v.received_at BETWEEN v_since AND v_now
                     GROUP BY v.device_id_hash
                    HAVING COUNT(*) > p_velocity_max)
           ) < p_min_devices;

    SELECT COUNT(*) INTO p_skipped
      FROM observations
     WHERE promoted = 0 AND skip_reason IS NOT NULL;

    -- rows still without a skip_reason passed every gate: write them in data.json's schema
    INSERT INTO packages (row_key, name, name_canon, version, python_version, platform_key,
                          install_success, import_success, error_type, error_log_snippet,
                          observed_at, source, observation_id)
    SELECT 'obs:' || s.observation_id,
           s.name, s.name_canon, s.version, s.python_version, s.platform_key,
           CASE WHEN s.outcome = 'success' OR s.norm_error IN ('import_error', 'abi_mismatch')
                THEN 1 ELSE 0 END,
           CASE WHEN s.outcome = 'success' THEN 1 ELSE 0 END,
           s.norm_error,
           CASE WHEN s.outcome = 'success' THEN NULL
                ELSE '[crowd-reported] error_type=' || s.norm_error END,
           v_now, 'crowd', s.observation_id
      FROM (SELECT o.*,
                   CASE WHEN o.outcome = 'success' THEN 'none'
                        WHEN o.error_type IN ('import_error', 'abi_mismatch', 'no_wheel',
                                              'build_error', 'timeout', 'unknown_error')
                             THEN o.error_type
                        ELSE 'unknown_error' END AS norm_error
              FROM observations o
             WHERE o.promoted = 0 AND o.skip_reason IS NULL) s;

    MERGE INTO device_reputation d
    USING (SELECT device_id_hash, COUNT(*) * p_reputation_increment AS delta
             FROM observations
            WHERE promoted = 0 AND skip_reason IS NULL
            GROUP BY device_id_hash) s
       ON (d.device_id_hash = s.device_id_hash)
     WHEN MATCHED THEN
          UPDATE SET d.score = d.score + s.delta, d.updated_at = v_now
     WHEN NOT MATCHED THEN
          INSERT (device_id_hash, score, updated_at)
          VALUES (s.device_id_hash, s.delta, v_now);

    UPDATE observations
       SET promoted = 1, promoted_at = v_now
     WHERE promoted = 0 AND skip_reason IS NULL;
    p_promoted := SQL%ROWCOUNT;

    IF p_dry_run = 1 THEN
        ROLLBACK TO before_promotion;
    ELSE
        COMMIT;
    END IF;
EXCEPTION
    WHEN OTHERS THEN
        ROLLBACK TO before_promotion;
        RAISE;
END promote_observations;
/
