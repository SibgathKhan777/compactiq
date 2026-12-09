"""
db.py - Oracle access layer for CompactIQ (python-oracledb, thin mode: no Oracle client needed).

Everything here is OPTIONAL. With no ORACLE_* settings (or without the oracledb package)
the app behaves exactly as before and uses the JSON files; callers treat DbUnavailable as
"use the JSON path". Nothing at import time touches the network or requires the driver.

Settings come from the environment, and from .env next to this file (never commit it):

    ORACLE_USER, ORACLE_PASSWORD, ORACLE_DSN       all three required
        ORACLE_DSN is host:port/service, or a tnsnames.ora alias when using a wallet
    ORACLE_WALLET_DIR                              Autonomous DB wallet folder (unzipped)
    ORACLE_WALLET_PASSWORD                         only if the wallet's ewallet.pem is encrypted
    ORACLE_POOL_MIN / ORACLE_POOL_MAX / ORACLE_POOL_INCREMENT     default 1 / 4 / 1

Failure behaviour (a request must never hang or break because the database is down):
  * connections come from a pool; waiting for one is capped at acquire_timeout_ms (2s)
  * the first failed connection attempt opens a circuit breaker for COOLDOWN_SECONDS, during
    which connection() raises DbUnavailable immediately instead of retrying
  * log_prediction() swallows every error and just returns False

CLI:
    python db.py init      apply schema.sql and plsql/*.sql (safe to re-run)
    python db.py status    show the (redacted) config, ping the database, count rows
"""

import argparse
import contextlib
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

from packaging.utils import canonicalize_name

from llm_fallback import _load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_FILE = os.path.join(HERE, "schema.sql")
PLSQL_DIR = os.path.join(HERE, "plsql")

COOLDOWN_SECONDS = 30

log = logging.getLogger("compactiq.db")

_load_dotenv()


class DbError(Exception):
    pass


class DbConfigError(DbError):
    """ORACLE_* settings are present but unusable (bad number, missing wallet folder)."""


class DbUnavailable(DbError):
    """Oracle can't be used right now (not configured, driver missing, or down). Use the JSON path."""


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

def _int_setting(env, name, default, minimum=1):
    raw = env.get(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError:
        raise DbConfigError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise DbConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class OracleConfig:
    user: str
    password: str = field(repr=False)
    dsn: str
    wallet_dir: Optional[str] = None
    wallet_password: Optional[str] = field(default=None, repr=False)
    pool_min: int = 1
    pool_max: int = 4
    pool_increment: int = 1
    acquire_timeout_ms: int = 2000
    connect_timeout_s: float = 5.0

    @classmethod
    def from_env(cls, env=None):
        """The config, or None when ORACLE_USER / ORACLE_PASSWORD / ORACLE_DSN aren't all set."""
        env = os.environ if env is None else env
        user, password, dsn = (env.get(k) for k in ("ORACLE_USER", "ORACLE_PASSWORD", "ORACLE_DSN"))
        if not (user and password and dsn):
            return None

        wallet_dir = env.get("ORACLE_WALLET_DIR") or None
        if wallet_dir:
            wallet_dir = os.path.abspath(os.path.expanduser(wallet_dir))
            if not os.path.isdir(wallet_dir):
                raise DbConfigError(f"ORACLE_WALLET_DIR is not a directory: {wallet_dir}")

        pool_min = _int_setting(env, "ORACLE_POOL_MIN", 1, minimum=0)
        pool_max = _int_setting(env, "ORACLE_POOL_MAX", 4)
        pool_increment = _int_setting(env, "ORACLE_POOL_INCREMENT", 1)
        if pool_min > pool_max:
            raise DbConfigError(f"ORACLE_POOL_MIN ({pool_min}) is larger than ORACLE_POOL_MAX ({pool_max})")

        return cls(user=user, password=password, dsn=dsn, wallet_dir=wallet_dir,
                   wallet_password=env.get("ORACLE_WALLET_PASSWORD") or None,
                   pool_min=pool_min, pool_max=pool_max, pool_increment=pool_increment)


def load_config():
    return OracleConfig.from_env()


def is_configured():
    """True when ORACLE_* settings are present. A broken config counts as configured, so the
    problem surfaces (and callers fall back) instead of being silently ignored."""
    try:
        return load_config() is not None
    except DbConfigError:
        return True


# --------------------------------------------------------------------------
# pool + circuit breaker
# --------------------------------------------------------------------------

_lock = threading.Lock()
_pool = None
_down_until = 0.0


def _driver():
    try:
        import oracledb
    except ImportError as exc:
        raise DbUnavailable("python-oracledb is not installed (pip install -r requirements-oracle.txt)") from exc
    return oracledb


def get_pool(cfg=None):
    """The process-wide pool, created on first use."""
    global _pool
    cfg = cfg or load_config()
    if cfg is None:
        raise DbUnavailable("Oracle is not configured")
    with _lock:
        if _pool is None:
            drv = _driver()
            kwargs = dict(
                user=cfg.user, password=cfg.password, dsn=cfg.dsn,
                min=cfg.pool_min, max=cfg.pool_max, increment=cfg.pool_increment,
                getmode=drv.POOL_GETMODE_TIMEDWAIT, wait_timeout=cfg.acquire_timeout_ms,
                tcp_connect_timeout=cfg.connect_timeout_s,
            )
            if cfg.wallet_dir:
                kwargs.update(config_dir=cfg.wallet_dir, wallet_location=cfg.wallet_dir)
                if cfg.wallet_password:
                    kwargs["wallet_password"] = cfg.wallet_password
            _pool = drv.create_pool(**kwargs)
        return _pool


def close_pool():
    global _pool
    with _lock:
        pool, _pool = _pool, None
    if pool is not None:
        with contextlib.suppress(Exception):
            pool.close(force=True)


def reset():
    """Close the pool and clear the circuit breaker (tests, and after changing settings)."""
    global _down_until
    close_pool()
    _down_until = 0.0


def _now():
    return time.monotonic()


def _trip(exc):
    global _down_until
    _down_until = _now() + COOLDOWN_SECONDS
    log.warning("Oracle unavailable, using the JSON path for %ds: %s: %s",
                COOLDOWN_SECONDS, type(exc).__name__, exc)


@contextlib.contextmanager
def connection():
    """Borrow a pooled connection; always handed back. Raises DbUnavailable when Oracle
    isn't configured, is in its failure cooldown, or a connection can't be obtained."""
    remaining = _down_until - _now()
    if remaining > 0:
        raise DbUnavailable(f"Oracle marked unavailable for another {remaining:.0f}s after a recent failure")
    try:
        cfg = load_config()
        if cfg is None:
            raise DbUnavailable("Oracle is not configured")
        pool = get_pool(cfg)
        conn = pool.acquire()
    except DbUnavailable:
        raise
    except Exception as exc:
        _trip(exc)
        raise DbUnavailable(f"could not get an Oracle connection: {exc}") from exc
    try:
        yield conn
    finally:
        with contextlib.suppress(Exception):
            pool.release(conn)


def status():
    """Cheap snapshot for /api/health: never connects."""
    remaining = max(0.0, _down_until - _now())
    return {"configured": is_configured(), "in_cooldown": remaining > 0,
            "cooldown_seconds_left": round(remaining)}


# --------------------------------------------------------------------------
# value helpers
# --------------------------------------------------------------------------

def _clip(value, limit):
    return None if value is None else str(value)[:limit]


def _bit(value):
    return None if value is None else int(bool(value))


def utc_naive(value):
    """ISO string or datetime -> naive UTC datetime (the schema stores UTC TIMESTAMPs)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _ora_code(exc):
    err = exc.args[0] if exc.args else None
    code = getattr(err, "code", None)
    if code is None:
        m = re.search(r"ORA-(\d{5})", str(exc))
        code = int(m.group(1)) if m else None
    return code


# --------------------------------------------------------------------------
# predictions log
# --------------------------------------------------------------------------

_INSERT_PREDICTION = """
    INSERT INTO predictions (name, name_canon, version, python_version, platform_key,
                             is_compatible, confidence, predicted_error_type,
                             is_known_package, is_known_platform, is_known_version,
                             reliability, model_version)
    VALUES (:name, :name_canon, :version, :python_version, :platform_key,
            :is_compatible, :confidence, :predicted_error_type,
            :is_known_package, :is_known_platform, :is_known_version,
            :reliability, :model_version)
"""


def prediction_binds(result, model_version=None):
    """Bind values for one /api/predict answer (the dict PyCompatModel.predict returns)."""
    return {
        "name": _clip(result["package"], 200),
        "name_canon": _clip(canonicalize_name(str(result["package"])), 200),
        "version": _clip(result["version"], 64),
        "python_version": _clip(result["python_version"], 8),
        "platform_key": _clip(result["platform"], 32),
        "is_compatible": _bit(result["is_compatible"]),
        "confidence": round(float(result["confidence"]), 4),
        "predicted_error_type": _clip(result.get("predicted_error_type"), 32),
        "is_known_package": _bit(result.get("is_known_package")),
        "is_known_platform": _bit(result.get("is_known_platform")),
        "is_known_version": _bit(result.get("is_known_version")),
        "reliability": _clip(result.get("reliability"), 8),
        "model_version": _clip(model_version, 32),
    }


def log_prediction(result, model_version=None):
    """Record one prediction. Best effort by design: returns False instead of raising."""
    if not is_configured():
        return False
    try:
        binds = prediction_binds(result, model_version)
        # Oracle stores '' as NULL, and these columns are NOT NULL: a request with an empty
        # package/version/python/platform could never be stored. Skip it quietly rather than
        # raise an ORA-01400 warning for every malformed request.
        if not all(binds[k] for k in ("name", "version", "python_version", "platform_key")):
            log.debug("not logging a prediction with an empty package/version/python/platform")
            return False
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_INSERT_PREDICTION, binds)
            conn.commit()
        return True
    except Exception as exc:
        log.warning("could not log prediction: %s: %s", type(exc).__name__, exc)
        return False


# --------------------------------------------------------------------------
# most_incompatible_packages procedure
# --------------------------------------------------------------------------

def most_incompatible(error_type=None, platform_key=None, limit=10):
    """Call most_incompatible_packages; returns a list of row dicts (lower-case keys)."""
    limit = max(1, min(int(limit), 100))
    with connection() as conn:
        with conn.cursor() as cur:
            out = conn.cursor()
            cur.callproc("most_incompatible_packages", [error_type, platform_key, limit, out])
            columns = [d[0].lower() for d in out.description]
            rows = out.fetchall()
    result = []
    for row in rows:
        item = dict(zip(columns, row))
        for key in ("failures", "total_tests", "rank_in_type"):
            item[key] = int(item[key])
        item["failure_rate"] = float(item["failure_rate"])
        result.append(item)
    return result


# --------------------------------------------------------------------------
# observations + promotion
# --------------------------------------------------------------------------

_INSERT_OBSERVATION = """
    INSERT INTO observations (observation_id, name, name_canon, version, python_version,
                              os_name, arch, platform_key, outcome, error_type,
                              device_id_hash, observed_via, received_at, promoted, promoted_at)
    VALUES (:observation_id, :name, :name_canon, :version, :python_version,
            :os_name, :arch, :platform_key, :outcome, :error_type,
            :device_id_hash, :observed_via, :received_at, :promoted, :promoted_at)
"""


def observation_binds(record):
    """Bind values for one observation record (the observation_store / observations.jsonl shape)."""
    return {
        "observation_id": record["id"],
        "name": _clip(record["package"], 200),
        "name_canon": _clip(canonicalize_name(str(record["package"])), 200),
        "version": _clip(record["version"], 64),
        "python_version": _clip(record["python_version"], 8),
        "os_name": _clip(record.get("os"), 32),
        "arch": _clip(record.get("arch"), 32),
        "platform_key": _clip(record.get("platform_key"), 32),
        "outcome": record["outcome"],
        "error_type": _clip(record.get("error_type"), 32),
        "device_id_hash": _clip(record["device_id_hash"], 128),
        "observed_via": _clip(record["observed_via"], 16),
        "received_at": utc_naive(record["received_at"]),
        "promoted": _bit(record.get("promoted", False)),
        "promoted_at": utc_naive(record.get("promoted_at")),
    }


def insert_observation(record):
    """Store one observation. Raises (DbUnavailable or a driver error) so the caller can fall
    back to observations.jsonl and not lose it."""
    binds = observation_binds(record)
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_INSERT_OBSERVATION, binds)
        conn.commit()


_PENDING_PYPI_CHECKS = """
    SELECT name_canon, version, platform_key, python_version, MIN(name) AS name
      FROM observations
     WHERE promoted = 0 AND platform_key IS NOT NULL
       AND (live_checked_at IS NULL OR live_checked_at < :stale_before)
     GROUP BY name_canon, version, platform_key, python_version
"""

_UPDATE_PYPI_VERDICT = """
    UPDATE observations
       SET live_exists = :live_exists, live_build_available = :live_build_available,
           live_note = :live_note, live_checked_at = :live_checked_at
     WHERE promoted = 0 AND name_canon = :name_canon AND version = :version
       AND platform_key = :platform_key AND python_version = :python_version
"""


def corroborate_observations(live_check=None, recheck_after_hours=24):
    """
    Ask PyPI (live_verify.check_platform_wheel) about every distinct pending
    (package, version, platform, python) and record the verdict on its observations, which is
    what the promote_observations procedure reads. The network lives here, not in the
    database. A definitive answer is cached for recheck_after_hours; a network error leaves
    the row unchecked so the next run tries again. Returns how many combinations were checked.
    """
    if live_check is None:
        from live_verify import check_platform_wheel as live_check
    now = utc_naive(datetime.now(timezone.utc))
    stale_before = now - timedelta(hours=recheck_after_hours)
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_PENDING_PYPI_CHECKS, {"stale_before": stale_before})
            pending = cur.fetchall()
        checked = 0
        for name_canon, version, platform_key, python_version, name in pending:
            info = live_check(name, version, platform_key, python_version)
            exists = info.get("exists")
            if exists is None:
                verdict = {"live_exists": None, "live_build_available": None,
                           "live_note": _clip(info.get("reason"), 400), "live_checked_at": None}
            else:
                build = bool(info.get("wheel_available") or info.get("sdist_available"))
                verdict = {"live_exists": _bit(exists),
                           "live_build_available": _bit(build) if exists else 0,
                           "live_note": None if exists else _clip(info.get("reason"), 400),
                           "live_checked_at": now}
            with conn.cursor() as cur:
                cur.execute(_UPDATE_PYPI_VERDICT, {**verdict, "name_canon": name_canon, "version": version,
                                                    "platform_key": platform_key, "python_version": python_version})
            checked += 1
        conn.commit()
    return checked


def promote_observations(dry_run=False, corroborate=True, live_check=None, **thresholds):
    """
    Promote corroborated observations into PACKAGES: first fill in the PyPI verdicts, then
    run the promote_observations PL/SQL procedure. Thresholds default to the constants in
    promote_observations.py so the JSON and Oracle paths gate identically. A dry run still
    records PyPI verdicts (they're facts about PyPI, not promotion state) but promotes nothing.
    """
    import promote_observations as py_path
    params = {
        "reputation_threshold": py_path.REPUTATION_THRESHOLD,
        "min_devices": py_path.MIN_INDEPENDENT_DEVICES,
        "velocity_window_secs": py_path.VELOCITY_WINDOW_SECONDS,
        "velocity_max": py_path.VELOCITY_MAX_PER_WINDOW,
        "reputation_increment": py_path.REPUTATION_INCREMENT_ON_PROMOTE,
    }
    unknown = set(thresholds) - set(params)
    if unknown:
        raise TypeError(f"unknown threshold(s): {sorted(unknown)}")
    params.update(thresholds)

    corroborated = corroborate_observations(live_check=live_check) if corroborate else 0
    with connection() as conn:
        with conn.cursor() as cur:
            promoted, skipped = cur.var(int), cur.var(int)
            cur.callproc("promote_observations", [
                params["reputation_threshold"], params["min_devices"], params["velocity_window_secs"],
                params["velocity_max"], params["reputation_increment"], 1 if dry_run else 0,
                promoted, skipped,
            ])
            return {"promoted": int(promoted.getvalue() or 0), "skipped": int(skipped.getvalue() or 0),
                    "dry_run": bool(dry_run), "corroborated": corroborated}


# --------------------------------------------------------------------------
# applying schema.sql / plsql/*.sql
# --------------------------------------------------------------------------

# ORA codes meaning "this object is already there": re-running init is not an error.
ALREADY_EXISTS = {955, 1408, 1430, 2260, 2261, 2275}


def _has_code(chunk):
    return any(line.strip() and not line.strip().startswith("--") for line in chunk.splitlines())


def split_sql(text, plsql=False):
    """Split a script into statements: PL/SQL units end with a lone '/' line, DDL statements
    with a semicolon at the end of a line. Full-line '--' comments are dropped from DDL."""
    if plsql:
        return [c.strip() for c in re.split(r"^[ \t]*/[ \t]*$", text, flags=re.M) if _has_code(c)]
    body = "\n".join(line for line in text.splitlines() if not line.strip().startswith("--"))
    return [s.strip() for s in re.split(r";[ \t]*(?:\r?\n|$)", body) if s.strip()]


def apply_sql_file(conn, path, plsql=None):
    """Run every statement in a .sql file, skipping 'already exists' errors. Returns counts."""
    drv = _driver()
    plsql = os.path.dirname(os.path.abspath(path)) == os.path.abspath(PLSQL_DIR) if plsql is None else plsql
    with open(path, encoding="utf-8") as f:
        statements = split_sql(f.read(), plsql=plsql)
    applied = skipped = 0
    with conn.cursor() as cur:
        for stmt in statements:
            try:
                cur.execute(stmt)
                applied += 1
            except drv.DatabaseError as exc:
                if _ora_code(exc) in ALREADY_EXISTS:
                    skipped += 1
                    continue
                raise
    return {"file": os.path.basename(path), "applied": applied, "already_present": skipped}


def compile_errors(conn):
    """Rows from USER_ERRORS: PL/SQL that was stored but does not compile."""
    with conn.cursor() as cur:
        cur.execute("SELECT name, type, line, text FROM user_errors WHERE attribute = 'ERROR' ORDER BY name, sequence")
        return cur.fetchall()


def init_schema():
    """Apply schema.sql then plsql/*.sql, and fail loudly if any procedure doesn't compile."""
    results = []
    with connection() as conn:
        results.append(apply_sql_file(conn, SCHEMA_FILE, plsql=False))
        for name in sorted(os.listdir(PLSQL_DIR)):
            if name.endswith(".sql"):
                results.append(apply_sql_file(conn, os.path.join(PLSQL_DIR, name), plsql=True))
        errors = compile_errors(conn)
    if errors:
        detail = "; ".join(f"{n} line {line}: {t}" for n, _type, line, t in errors)
        raise DbError(f"PL/SQL stored but does not compile: {detail}")
    return results


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_status():
    try:
        cfg = load_config()
    except DbConfigError as exc:
        print(f"config error: {exc}")
        return 1
    if cfg is None:
        print("Oracle is not configured: set ORACLE_USER, ORACLE_PASSWORD and ORACLE_DSN (see .env.example)")
        return 1
    print(f"config: {cfg}")
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                for table in ("packages", "observations", "predictions", "device_reputation"):
                    try:
                        cur.execute(f"SELECT COUNT(*) FROM {table}")
                        print(f"  {table:<18}{cur.fetchone()[0]} rows")
                    except Exception as exc:
                        code = _ora_code(exc)
                        print(f"  {table:<18}missing (ORA-{code:05d}), run: python db.py init" if code
                              else f"  {table:<18}unreadable: {exc}")
        print("connected OK")
        return 0
    except DbUnavailable as exc:
        print(f"cannot connect: {exc}")
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="CompactIQ Oracle helper")
    parser.add_argument("command", choices=["init", "status"])
    args = parser.parse_args(argv)
    if args.command == "status":
        return _print_status()
    try:
        for r in init_schema():
            print(f"{r['file']}: {r['applied']} applied, {r['already_present']} already present")
        print("schema and procedures are in place")
        return 0
    except DbError as exc:
        print(f"init failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
