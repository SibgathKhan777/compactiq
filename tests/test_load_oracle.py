"""load_oracle.py: row mapping (pure), batching and ordering against a fake connection."""
import json
import os
from collections import Counter
from datetime import datetime

import pytest

import db
import load_oracle
from tests.fakes import FakeConnection

ROW = {"package": "SQLAlchemy", "version": "2.0.45", "python_version": "3.12", "platform": "darwin_x86_64",
       "install_success": True, "import_success": False, "error_type": "import_error",
       "error_log_snippet": "ImportError: boom", "timestamp": "2026-02-24T16:40:23"}


class TestPackageMapping:
    def test_one_row(self):
        b = load_oracle.package_binds(ROW, Counter())
        assert b["row_key"] == "sqlalchemy|2.0.45|3.12|darwin_x86_64"
        assert (b["name"], b["name_canon"]) == ("SQLAlchemy", "sqlalchemy")
        assert (b["install_success"], b["import_success"]) == (1, 0)
        assert b["observed_at"] == datetime(2026, 2, 24, 16, 40, 23) and b["source"] == "curated"

    def test_empty_snippet_becomes_null_because_oracle_has_no_empty_string(self):
        assert load_oracle.package_binds({**ROW, "error_log_snippet": ""}, Counter())["error_log_snippet"] is None

    def test_rows_the_json_promotion_script_appended_load_as_crowd(self):
        row = {**ROW, "error_log_snippet": "[crowd-reported] error_type=build_error"}
        assert load_oracle.package_binds(row, Counter())["source"] == "crowd"

    def test_duplicate_natural_keys_stay_distinct_and_deterministic(self):
        keys = [b["row_key"] for b in load_oracle.build_package_binds([ROW, ROW, ROW])]
        assert keys == ["sqlalchemy|2.0.45|3.12|darwin_x86_64",
                        "sqlalchemy|2.0.45|3.12|darwin_x86_64#2",
                        "sqlalchemy|2.0.45|3.12|darwin_x86_64#3"]

    def test_canonical_name_variants_collapse_to_one_key_prefix(self):
        keys = {b["row_key"].split("|")[0] for b in load_oracle.build_package_binds(
            [{**ROW, "package": "Foo_Bar"}, {**ROW, "package": "foo-bar", "version": "2"}])}
        assert keys == {"foo-bar"}

    def test_a_bad_row_is_reported_with_its_position(self):
        with pytest.raises(ValueError, match=r"data row 1: KeyError"):
            load_oracle.build_package_binds([ROW, {"package": "x"}])

    def test_overlong_values_are_clipped(self):
        b = load_oracle.package_binds({**ROW, "error_log_snippet": "x" * 5000}, Counter())
        assert len(b["error_log_snippet"]) == 1000


class TestRealDataFile:
    """data.json must satisfy schema.sql's constraints and column sizes, or the real load would fail."""

    @pytest.fixture(scope="class")
    def binds(self):
        with open(load_oracle.DATA_FILE, encoding="utf-8") as f:
            return load_oracle.build_package_binds(json.load(f))

    def test_every_row_has_a_unique_key(self, binds):
        assert len(binds) > 5000
        assert len({b["row_key"] for b in binds}) == len(binds)

    def test_values_respect_the_schema(self, binds):
        limits = {"row_key": 400, "name": 200, "name_canon": 200, "version": 64, "python_version": 8,
                  "platform_key": 32, "error_type": 32, "error_log_snippet": 1000}
        for b in binds:
            for col, limit in limits.items():
                assert b[col] is None or len(b[col]) <= limit, (col, b["row_key"])
            assert b["import_success"] <= b["install_success"], b["row_key"]    # ck_pkg_import_needs_install
            assert b["source"] in ("curated", "crowd")


class TestObservationMapping:
    def test_binds_reuse_the_db_module_mapping(self):
        rec = {"id": "abc", "package": "torch", "version": "2.8.0", "python_version": "3.12", "os": "linux",
               "arch": "x86_64", "platform_key": "linux_x86_64", "outcome": "fail", "error_type": None,
               "device_id_hash": "d", "observed_via": "auto", "received_at": "2026-09-10T18:21:34+00:00",
               "promoted": True, "promoted_at": "2026-09-10T18:30:00"}
        (b,) = load_oracle.build_observation_binds([rec])
        assert b == db.observation_binds(rec) and b["promoted"] == 1

    def test_a_bad_record_is_reported_with_its_position(self):
        with pytest.raises(ValueError, match=r"observation 0"):
            load_oracle.build_observation_binds([{"id": "x"}])


class FakeCounts(FakeConnection):
    """COUNT(*) grows by however many rows were MERGEd, like a real insert-only load."""
    def __init__(self):
        super().__init__()
        self.rows = 0

    def cursor(self):
        cur = super().cursor()
        outer = self
        real_execute, real_many = cur.execute, cur.executemany

        def execute(sql, params=None):
            real_execute(sql, params)
            if "COUNT(*)" in sql:
                cur._rows = [(outer.rows,)]

        def executemany(sql, seq):
            seq = list(seq)
            real_many(sql, seq)
            outer.rows += len(seq)
        cur.execute, cur.executemany = execute, executemany
        return cur


class TestLoading:
    def test_batches_commit_once_and_counts_come_from_the_table(self):
        conn = FakeCounts()
        rows = [{**ROW, "version": str(i)} for i in range(2500)]
        info = load_oracle.load_packages(conn, rows)
        batches = conn.statements("executemany")
        assert [len(b[2]) for b in batches] == [1000, 1000, 500]
        assert all(b[1].startswith("MERGE INTO packages") for b in batches)
        assert conn.commits == 1
        assert info == {"rows_in_file": 2500, "inserted": 2500, "already_present_or_updated": 0}

    def test_reloading_the_same_rows_reports_zero_inserted(self):
        conn = FakeCounts()
        conn.rows = 10                     # table already holds them: MERGE adds nothing new
        orig = conn.cursor

        def cursor():
            cur = orig()
            many = cur.executemany
            cur.executemany = lambda sql, seq: (many(sql, seq), setattr(conn, "rows", 10))[0]
            return cur
        conn.cursor = cursor
        info = load_oracle.load_packages(conn, [{**ROW, "version": str(i)} for i in range(10)])
        assert info["inserted"] == 0 and info["already_present_or_updated"] == 10

    def test_dry_run_never_touches_the_database(self, tmp_path, monkeypatch):
        def explode(*a, **k):
            raise AssertionError("dry run must not connect")
        monkeypatch.setattr(db, "connection", explode)
        data = tmp_path / "d.json"
        data.write_text(json.dumps([ROW]))
        summary = load_oracle.run(str(data), str(tmp_path / "none.jsonl"), str(tmp_path / "none.json"), dry_run=True)
        assert summary["packages"]["rows_in_file"] == 1 and summary["observations"] is None

    def test_validation_happens_before_any_database_work(self, tmp_path, monkeypatch):
        def explode(*a, **k):
            raise AssertionError("must fail validation before connecting")
        monkeypatch.setattr(db, "connection", explode)
        data = tmp_path / "d.json"
        data.write_text(json.dumps([{"package": "x"}]))
        with pytest.raises(ValueError, match="data row 0"):
            load_oracle.run(str(data), str(tmp_path / "n.jsonl"), str(tmp_path / "n.json"))

    def test_observations_load_before_packages_because_of_the_foreign_key(self, tmp_path, monkeypatch):
        conn = FakeCounts()

        class Ctx:
            def __enter__(self): return conn
            def __exit__(self, *a): return False
        monkeypatch.setattr(db, "connection", lambda: Ctx())
        data = tmp_path / "d.json"
        data.write_text(json.dumps([ROW]))
        obs = tmp_path / "o.jsonl"
        obs.write_text(json.dumps({"id": "i1", "package": "torch", "version": "2.8.0", "python_version": "3.12",
                                   "os": "linux", "arch": "x86_64", "platform_key": "linux_x86_64",
                                   "outcome": "fail", "error_type": None, "device_id_hash": "d",
                                   "observed_via": "auto", "received_at": "2026-09-10T18:21:34+00:00",
                                   "promoted": False, "promoted_at": None}) + "\n")
        rep = tmp_path / "r.json"
        rep.write_text(json.dumps({"devA": 3}))
        load_oracle.run(str(data), str(obs), str(rep))
        order = [sql.split()[2] for _, sql, _ in conn.statements("executemany")]
        assert order == ["observations", "device_reputation", "packages"]

    def test_cli_reports_bad_input_and_returns_nonzero(self, tmp_path, capsys):
        data = tmp_path / "d.json"
        data.write_text(json.dumps([{"package": "x"}]))
        code = load_oracle.main(["--data", str(data), "--observations", str(tmp_path / "n"),
                                 "--reputation", str(tmp_path / "m"), "--dry-run"])
        assert code == 1 and "load failed" in capsys.readouterr().err
