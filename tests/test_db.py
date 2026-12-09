"""db.py against a fake driver: configuration, pooling, the failure cooldown, and every helper."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest

import db
import promote_observations as json_path
from tests.fakes import FakeDatabaseError


# --------------------------------------------------------------------------- configuration

class TestConfig:
    def test_not_configured_without_settings(self):
        assert db.OracleConfig.from_env({}) is None
        assert db.is_configured() is False

    def test_partial_settings_do_not_count(self):
        assert db.OracleConfig.from_env({"ORACLE_USER": "u", "ORACLE_DSN": "h:1/s"}) is None

    def test_full_settings_and_defaults(self):
        cfg = db.OracleConfig.from_env({"ORACLE_USER": "u", "ORACLE_PASSWORD": "p", "ORACLE_DSN": "h:1521/svc"})
        assert (cfg.user, cfg.password, cfg.dsn, cfg.wallet_dir) == ("u", "p", "h:1521/svc", None)
        assert (cfg.pool_min, cfg.pool_max, cfg.pool_increment) == (1, 4, 1)

    def test_wallet_dir_is_resolved_and_must_exist(self, tmp_path):
        env = {"ORACLE_USER": "u", "ORACLE_PASSWORD": "p", "ORACLE_DSN": "alias_high",
               "ORACLE_WALLET_DIR": str(tmp_path), "ORACLE_WALLET_PASSWORD": "wp"}
        cfg = db.OracleConfig.from_env(env)
        assert cfg.wallet_dir == str(tmp_path) and cfg.wallet_password == "wp"
        env["ORACLE_WALLET_DIR"] = str(tmp_path / "missing")
        with pytest.raises(db.DbConfigError, match="not a directory"):
            db.OracleConfig.from_env(env)

    @pytest.mark.parametrize("env_extra, message", [
        ({"ORACLE_POOL_MAX": "many"}, "must be an integer"),
        ({"ORACLE_POOL_MAX": "0"}, ">= 1"),
        ({"ORACLE_POOL_MIN": "9", "ORACLE_POOL_MAX": "3"}, "larger than"),
    ])
    def test_bad_pool_sizes_are_rejected(self, env_extra, message):
        env = {"ORACLE_USER": "u", "ORACLE_PASSWORD": "p", "ORACLE_DSN": "h:1/s", **env_extra}
        with pytest.raises(db.DbConfigError, match=message):
            db.OracleConfig.from_env(env)

    def test_secrets_never_appear_in_repr(self):
        cfg = db.OracleConfig.from_env({"ORACLE_USER": "u", "ORACLE_PASSWORD": "hunter2",
                                        "ORACLE_DSN": "h:1/s", "ORACLE_WALLET_PASSWORD": "walletpw"})
        assert "hunter2" not in repr(cfg) and "walletpw" not in repr(cfg)

    def test_broken_config_counts_as_configured(self, monkeypatch):
        """so the problem surfaces and callers fall back, instead of being silently ignored"""
        monkeypatch.setenv("ORACLE_USER", "u")
        monkeypatch.setenv("ORACLE_PASSWORD", "p")
        monkeypatch.setenv("ORACLE_DSN", "h:1/s")
        monkeypatch.setenv("ORACLE_POOL_MAX", "x")
        assert db.is_configured() is True


# --------------------------------------------------------------------------- pool + connection

class TestPool:
    def test_pool_gets_the_configured_arguments(self, fake_driver, oracle_env, monkeypatch):
        monkeypatch.setenv("ORACLE_POOL_MIN", "2")
        monkeypatch.setenv("ORACLE_POOL_MAX", "6")
        db.get_pool()
        kw = fake_driver.create_pool_calls[0]
        assert (kw["user"], kw["password"], kw["dsn"]) == ("app", "s3cret-pw", "dbhost:1521/svc")
        assert (kw["min"], kw["max"], kw["increment"]) == (2, 6, 1)
        assert kw["getmode"] == "TIMEDWAIT" and kw["wait_timeout"] == 2000
        assert "config_dir" not in kw and "wallet_location" not in kw

    def test_wallet_settings_are_passed_to_the_pool(self, fake_driver, oracle_env, monkeypatch, tmp_path):
        monkeypatch.setenv("ORACLE_WALLET_DIR", str(tmp_path))
        monkeypatch.setenv("ORACLE_WALLET_PASSWORD", "wp")
        db.get_pool()
        kw = fake_driver.create_pool_calls[0]
        assert kw["config_dir"] == str(tmp_path) and kw["wallet_location"] == str(tmp_path)
        assert kw["wallet_password"] == "wp"

    def test_pool_is_created_once_even_under_concurrency(self, fake_driver, oracle_env):
        barrier = threading.Barrier(8)

        def grab():
            barrier.wait()
            return db.get_pool()

        with ThreadPoolExecutor(8) as ex:
            pools = list(ex.map(lambda _: grab(), range(8)))
        assert len(fake_driver.create_pool_calls) == 1
        assert all(p is pools[0] for p in pools)

    def test_connection_is_always_released(self, fake_driver, oracle_env):
        with db.connection() as conn:
            assert conn is fake_driver.last_connection
        assert fake_driver.pools[0].released == [conn]
        with pytest.raises(ZeroDivisionError):
            with db.connection():
                1 / 0
        assert len(fake_driver.pools[0].released) == 2

    def test_unconfigured_never_touches_the_driver_or_trips_the_breaker(self, fake_driver):
        with pytest.raises(db.DbUnavailable, match="not configured"):
            with db.connection():
                pass
        assert fake_driver.create_pool_calls == []
        assert db.status()["in_cooldown"] is False

    def test_missing_driver_is_reported_as_unavailable(self, oracle_env, monkeypatch):
        def no_driver():
            raise db.DbUnavailable("python-oracledb is not installed")
        monkeypatch.setattr(db, "_driver", no_driver)
        with pytest.raises(db.DbUnavailable, match="not installed"):
            with db.connection():
                pass


class TestCircuitBreaker:
    def test_failed_connect_opens_a_cooldown_that_then_expires(self, fake_driver, oracle_env, monkeypatch):
        clock = {"t": 1000.0}
        monkeypatch.setattr(db, "_now", lambda: clock["t"])
        fake_driver.fail_create = ConnectionRefusedError("db is down")

        with pytest.raises(db.DbUnavailable, match="could not get an Oracle connection"):
            with db.connection():
                pass
        assert len(fake_driver.create_pool_calls) == 1
        assert db.status()["in_cooldown"] is True

        # while cooling down the driver is not even asked again
        with pytest.raises(db.DbUnavailable, match="marked unavailable"):
            with db.connection():
                pass
        assert len(fake_driver.create_pool_calls) == 1

        # after the cooldown it tries again, and recovers once the database is back
        clock["t"] += db.COOLDOWN_SECONDS + 1
        fake_driver.fail_create = None
        with db.connection() as conn:
            assert conn is fake_driver.last_connection
        assert len(fake_driver.create_pool_calls) == 2

    def test_pool_acquire_timeout_also_trips_it(self, fake_driver, oracle_env):
        fake_driver.fail_acquire = TimeoutError("pool exhausted")
        with pytest.raises(db.DbUnavailable):
            with db.connection():
                pass
        assert db.status()["in_cooldown"] is True

    def test_sql_errors_inside_the_block_do_not_trip_it(self, fake_driver, oracle_env):
        with pytest.raises(RuntimeError):
            with db.connection():
                raise RuntimeError("ORA-00942 or whatever")
        assert db.status()["in_cooldown"] is False

    def test_status_never_connects(self, fake_driver, oracle_env):
        assert db.status()["configured"] is True
        assert fake_driver.create_pool_calls == []


# --------------------------------------------------------------------------- prediction log

PREDICTION = {"package": "SQLAlchemy", "version": "2.0.45", "python_version": "3.12",
              "platform": "linux_x86_64", "is_compatible": True, "confidence": 0.97654321,
              "compatibility_probability": 0.97654321, "predicted_error_type": "none",
              "is_known_package": True, "is_known_platform": True, "is_known_version": False,
              "reliability": "high"}


class TestLogPrediction:
    def test_does_nothing_without_oracle(self, fake_driver):
        assert db.log_prediction(PREDICTION) is False
        assert fake_driver.create_pool_calls == []

    def test_inserts_one_row_and_commits(self, fake_driver, oracle_env):
        assert db.log_prediction(PREDICTION, model_version="1.0.0") is True
        conn = fake_driver.last_connection
        (_, sql, binds), = conn.statements()
        assert sql.startswith("INSERT INTO predictions")
        assert binds == {
            "name": "SQLAlchemy", "name_canon": "sqlalchemy", "version": "2.0.45", "python_version": "3.12",
            "platform_key": "linux_x86_64", "is_compatible": 1, "confidence": 0.9765,
            "predicted_error_type": "none", "is_known_package": 1, "is_known_platform": 1,
            "is_known_version": 0, "reliability": "high", "model_version": "1.0.0"}
        assert conn.commits == 1

    def test_overlong_inputs_are_clipped_to_the_column_sizes(self):
        binds = db.prediction_binds({**PREDICTION, "package": "p" * 500, "version": "v" * 500})
        assert len(binds["name"]) == 200 and len(binds["name_canon"]) == 200 and len(binds["version"]) == 64

    def test_missing_optional_fields_become_null(self):
        binds = db.prediction_binds({"package": "x", "version": "1", "python_version": "3.12",
                                     "platform": "linux_x86_64", "is_compatible": False, "confidence": 0.5})
        assert binds["is_known_package"] is None and binds["reliability"] is None and binds["is_compatible"] == 0

    @pytest.mark.parametrize("field", ["package", "version", "python_version", "platform"])
    def test_a_request_with_an_empty_field_is_skipped_without_touching_the_database(self, fake_driver, oracle_env, field):
        """Oracle stores '' as NULL and these columns are NOT NULL, so it could never be inserted."""
        assert db.log_prediction({**PREDICTION, field: ""}) is False
        assert fake_driver.create_pool_calls == []

    def test_database_down_returns_false_instead_of_raising(self, fake_driver, oracle_env):
        fake_driver.fail_create = ConnectionRefusedError("down")
        assert db.log_prediction(PREDICTION) is False

    def test_sql_error_returns_false_instead_of_raising(self, fake_driver, oracle_env):
        fake_driver.connection_factory = lambda: _conn_that_fails_on("INSERT INTO predictions")
        assert db.log_prediction(PREDICTION) is False


def _conn_that_fails_on(needle):
    from tests.fakes import FakeConnection
    return FakeConnection().on(needle, raises=FakeDatabaseError(1, "unique constraint"))


# --------------------------------------------------------------------------- most_incompatible

class TestMostIncompatible:
    DESC = [(n.upper(), None) for n in ("error_type", "package", "display_name", "failures",
                                        "total_tests", "failure_rate", "rank_in_type")]

    def _install(self, fake_driver, rows):
        def factory():
            from tests.fakes import FakeConnection
            conn = FakeConnection()

            def proc(args):
                args[3].description, args[3]._rows = self.DESC, rows
            conn.procs["most_incompatible_packages"] = proc
            return conn
        fake_driver.connection_factory = factory

    def test_calls_the_procedure_and_shapes_the_rows(self, fake_driver, oracle_env):
        self._install(fake_driver, [("no_wheel", "numpy", "numpy", 14, 29, 0.4828, 1)])
        out = db.most_incompatible("no_wheel", "linux_x86_64", 5)
        (_, name, args), = fake_driver.last_connection.statements("callproc")
        assert name == "most_incompatible_packages" and args[:3] == ["no_wheel", "linux_x86_64", 5]
        assert out == [{"error_type": "no_wheel", "package": "numpy", "display_name": "numpy",
                        "failures": 14, "total_tests": 29, "failure_rate": 0.4828, "rank_in_type": 1}]

    @pytest.mark.parametrize("asked, sent", [(0, 1), (-5, 1), (500, 100), (7, 7)])
    def test_limit_is_clamped(self, fake_driver, oracle_env, asked, sent):
        self._install(fake_driver, [])
        db.most_incompatible(limit=asked)
        (_, _, args), = fake_driver.last_connection.statements("callproc")
        assert args[2] == sent

    def test_none_filters_are_passed_as_null(self, fake_driver, oracle_env):
        self._install(fake_driver, [])
        db.most_incompatible()
        (_, _, args), = fake_driver.last_connection.statements("callproc")
        assert args[:3] == [None, None, 10]

    def test_unavailable_propagates_so_the_caller_can_fall_back(self):
        with pytest.raises(db.DbUnavailable):
            db.most_incompatible()


# --------------------------------------------------------------------------- observations

OBSERVATION = {"id": "11111111-2222-3333-4444-555555555555", "package": "Requests", "version": "2.32.5",
               "python_version": "3.12", "os": "linux", "arch": "x86_64", "platform_key": "linux_x86_64",
               "outcome": "fail", "error_type": "build_error", "device_id_hash": "dev-1", "observed_via": "auto",
               "received_at": "2026-09-10T18:21:34+02:00", "promoted": False, "promoted_at": None}


class TestObservations:
    def test_binds_use_canonical_names_utc_times_and_int_flags(self):
        b = db.observation_binds(OBSERVATION)
        assert b["name"] == "Requests" and b["name_canon"] == "requests"
        assert b["received_at"] == datetime(2026, 9, 10, 16, 21, 34)       # +02:00 converted to UTC, naive
        assert b["promoted"] == 0 and b["promoted_at"] is None
        assert b["os_name"] == "linux" and b["observation_id"] == OBSERVATION["id"]

    def test_unmapped_platform_stays_null(self):
        assert db.observation_binds({**OBSERVATION, "platform_key": None})["platform_key"] is None

    def test_insert_executes_and_commits(self, fake_driver, oracle_env):
        db.insert_observation(OBSERVATION)
        conn = fake_driver.last_connection
        (_, sql, binds), = conn.statements()
        assert sql.startswith("INSERT INTO observations") and binds["observation_id"] == OBSERVATION["id"]
        assert conn.commits == 1

    def test_insert_raises_when_unavailable_so_the_api_can_use_the_jsonl_fallback(self):
        with pytest.raises(db.DbUnavailable):
            db.insert_observation(OBSERVATION)

    @pytest.mark.parametrize("value, expected", [
        (None, None),
        ("2026-01-02T03:04:05", datetime(2026, 1, 2, 3, 4, 5)),
        ("2026-01-02T03:04:05+00:00", datetime(2026, 1, 2, 3, 4, 5)),
        ("2026-01-02T03:04:05-05:00", datetime(2026, 1, 2, 8, 4, 5)),
    ])
    def test_utc_naive(self, value, expected):
        assert db.utc_naive(value) == expected


# --------------------------------------------------------------------------- PyPI corroboration

class TestCorroborate:
    PENDING = [("requests", "2.32.5", "linux_x86_64", "3.12", "requests"),
               ("pywin32", "308", "linux_x86_64", "3.12", "pywin32"),
               ("fakepkg", "9.9.9", "linux_x86_64", "3.12", "fakepkg"),
               ("netfail", "1.0", "linux_x86_64", "3.12", "netfail")]

    @staticmethod
    def stub(name, version, platform_key, python_version):
        return {
            "requests": {"exists": True, "wheel_available": True, "sdist_available": False},
            "pywin32": {"exists": True, "wheel_available": False, "sdist_available": False},
            "fakepkg": {"exists": False, "reason": "version_not_found"},
            "netfail": {"exists": None, "reason": "network_error:URLError"},
        }[name]

    def test_each_verdict_is_recorded_correctly(self, fake_driver, oracle_env):
        from tests.fakes import FakeConnection
        fake_driver.connection_factory = lambda: FakeConnection().on("MIN(name)", rows=self.PENDING)
        assert db.corroborate_observations(live_check=self.stub) == 4
        conn = fake_driver.last_connection
        updates = {b["name_canon"]: b for _, sql, b in conn.statements() if sql.startswith("UPDATE observations")}
        assert (updates["requests"]["live_exists"], updates["requests"]["live_build_available"]) == (1, 1)
        assert (updates["pywin32"]["live_exists"], updates["pywin32"]["live_build_available"]) == (1, 0)
        assert (updates["fakepkg"]["live_exists"], updates["fakepkg"]["live_build_available"]) == (0, 0)
        assert updates["fakepkg"]["live_note"] == "version_not_found"
        # definitive answers are timestamped (cached); a network error is NOT, so it is retried next run
        assert updates["requests"]["live_checked_at"] is not None
        assert updates["netfail"]["live_exists"] is None and updates["netfail"]["live_checked_at"] is None
        assert conn.commits == 1

    def test_only_stale_or_unchecked_rows_are_selected(self, fake_driver, oracle_env):
        from tests.fakes import FakeConnection
        fake_driver.connection_factory = lambda: FakeConnection().on("MIN(name)", rows=[])
        assert db.corroborate_observations(live_check=self.stub, recheck_after_hours=6) == 0
        (_, sql, binds), = fake_driver.last_connection.statements()
        assert "live_checked_at IS NULL OR live_checked_at < :stale_before" in sql
        assert isinstance(binds["stale_before"], datetime)


# --------------------------------------------------------------------------- promotion

class TestPromote:
    def _install(self, fake_driver, promoted=3, skipped=5, pending=()):
        from tests.fakes import FakeConnection

        def factory():
            conn = FakeConnection().on("MIN(name)", rows=list(pending))

            def proc(args):
                args[6].value, args[7].value = promoted, skipped
            conn.procs["promote_observations"] = proc
            return conn
        fake_driver.connection_factory = factory

    def test_defaults_come_from_the_json_path_constants(self, fake_driver, oracle_env):
        self._install(fake_driver)
        result = db.promote_observations(corroborate=False)
        (_, name, args), = [c for c in fake_driver.last_connection.calls if c[0] == "callproc"]
        assert name == "promote_observations"
        assert args[:6] == [json_path.REPUTATION_THRESHOLD, json_path.MIN_INDEPENDENT_DEVICES,
                            json_path.VELOCITY_WINDOW_SECONDS, json_path.VELOCITY_MAX_PER_WINDOW,
                            json_path.REPUTATION_INCREMENT_ON_PROMOTE, 0]
        assert result == {"promoted": 3, "skipped": 5, "dry_run": False, "corroborated": 0}

    def test_dry_run_flag_and_threshold_overrides(self, fake_driver, oracle_env):
        self._install(fake_driver)
        result = db.promote_observations(dry_run=True, corroborate=False, min_devices=3, velocity_max=7)
        (_, _, args), = [c for c in fake_driver.last_connection.calls if c[0] == "callproc"]
        assert args[1] == 3 and args[3] == 7 and args[5] == 1
        assert result["dry_run"] is True

    def test_unknown_threshold_is_rejected(self, fake_driver, oracle_env):
        with pytest.raises(TypeError, match="unknown threshold"):
            db.promote_observations(corroborate=False, reputation_treshold=1)

    def test_corroboration_runs_first_by_default(self, fake_driver, oracle_env):
        self._install(fake_driver, pending=TestCorroborate.PENDING[:1])
        result = db.promote_observations(live_check=TestCorroborate.stub)
        assert result["corroborated"] == 1

    def test_unavailable_propagates(self):
        with pytest.raises(db.DbUnavailable):
            db.promote_observations(corroborate=False)


# --------------------------------------------------------------------------- schema files

class TestSqlFiles:
    def test_ddl_split_drops_comments_and_keeps_semicolons_inside_strings(self):
        text = "-- header; with a semicolon\nCREATE TABLE a (x NUMBER);\n\nCOMMENT ON TABLE a IS 'one; two';\n"
        assert db.split_sql(text) == ["CREATE TABLE a (x NUMBER)", "COMMENT ON TABLE a IS 'one; two'"]

    def test_plsql_split_on_slash_keeps_the_final_semicolon(self):
        text = "-- doc\nCREATE OR REPLACE PROCEDURE p AS\nBEGIN\n  NULL;\nEND p;\n/\n-- trailing comment only\n"
        (stmt,) = db.split_sql(text, plsql=True)
        assert stmt.endswith("END p;") and "CREATE OR REPLACE PROCEDURE p" in stmt

    def test_the_real_schema_file_parses_into_well_formed_statements(self):
        with open(db.SCHEMA_FILE, encoding="utf-8") as f:
            stmts = db.split_sql(f.read())
        tables = [s.split()[2].lower() for s in stmts if s.startswith("CREATE TABLE")]
        assert tables == ["observations", "device_reputation", "packages", "predictions"]   # FK order matters
        assert all(s.split()[0] in ("CREATE", "COMMENT") and not s.endswith(";") for s in stmts)
        assert sum(s.startswith("CREATE INDEX") for s in stmts) >= 8

    def test_each_plsql_file_is_exactly_one_procedure(self):
        names = sorted(n for n in os.listdir(db.PLSQL_DIR) if n.endswith(".sql"))
        assert names == ["most_incompatible_packages.sql", "promote_observations.sql"]
        for n in names:
            with open(os.path.join(db.PLSQL_DIR, n), encoding="utf-8") as f:
                (stmt,) = db.split_sql(f.read(), plsql=True)
            proc = n[:-4]
            # the leading doc comment stays in the chunk (Oracle accepts it); the unit itself must follow
            assert f"\nCREATE OR REPLACE PROCEDURE {proc} (" in "\n" + stmt and stmt.rstrip().endswith(f"END {proc};")

    def test_already_existing_objects_are_skipped_but_other_errors_are_not(self, fake_driver, tmp_path):
        from tests.fakes import FakeConnection
        sql = tmp_path / "x.sql"
        sql.write_text("CREATE TABLE t1 (a NUMBER);\nCREATE TABLE t2 (a NUMBER);\nCREATE TABLE t3 (a NUMBER);\n")
        conn = FakeConnection().on("CREATE TABLE t2", raises=FakeDatabaseError(955))
        assert db.apply_sql_file(conn, str(sql), plsql=False) == {"file": "x.sql", "applied": 2, "already_present": 1}
        conn = FakeConnection().on("CREATE TABLE t2", raises=FakeDatabaseError(942))
        with pytest.raises(FakeDatabaseError):
            db.apply_sql_file(conn, str(sql), plsql=False)

    def test_init_applies_everything_and_reports_per_file(self, fake_driver, oracle_env):
        results = db.init_schema()
        assert [r["file"] for r in results] == ["schema.sql", "most_incompatible_packages.sql", "promote_observations.sql"]

    def test_init_fails_loudly_when_a_procedure_does_not_compile(self, fake_driver, oracle_env):
        """oracledb stores PL/SQL that doesn't compile without raising, so init must check USER_ERRORS."""
        from tests.fakes import FakeConnection
        fake_driver.connection_factory = lambda: FakeConnection().on(
            "user_errors", rows=[("PROMOTE_OBSERVATIONS", "PROCEDURE", 12, "PLS-00201: identifier must be declared")])
        with pytest.raises(db.DbError, match="does not compile"):
            db.init_schema()


class TestCli:
    def test_status_without_configuration(self, capsys):
        assert db.main(["status"]) == 1
        assert "not configured" in capsys.readouterr().out

    def test_status_prints_counts_and_never_the_password(self, fake_driver, oracle_env, capsys):
        from tests.fakes import FakeConnection
        fake_driver.connection_factory = lambda: FakeConnection().on("SELECT COUNT(*)", rows=[(42,)])
        assert db.main(["status"]) == 0
        out = capsys.readouterr().out
        assert "packages" in out and "42 rows" in out and "s3cret-pw" not in out and "connected OK" in out

    def test_init_command(self, fake_driver, oracle_env, capsys):
        assert db.main(["init"]) == 0
        assert "schema and procedures are in place" in capsys.readouterr().out
