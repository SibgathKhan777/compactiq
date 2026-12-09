"""
Runs the real schema, PL/SQL, loader and endpoints against a real Oracle database.

SKIPPED unless you point it at a TEST database. It DROPS AND RECREATES the CompactIQ tables
and procedures in that schema, so use a throwaway user, never your real one:

    ORACLE_TEST_USER=compactiq ORACLE_TEST_PASSWORD=... ORACLE_TEST_DSN=localhost:1521/FREEPDB1 \
    ORACLE_TEST_CONFIRM_RESET=yes  pytest tests/test_oracle_integration.py -v

A throwaway local database:
    docker run -d -p 1521:1521 -e ORACLE_PASSWORD=sys_pw -e APP_USER=compactiq \
        -e APP_USER_PASSWORD=app_pw gvenzl/oracle-free:slim-faststart
"""
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

import api_server
import db
import json_fallback
import load_oracle
import promote_observations as json_path

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.skipif(
        not (os.environ.get("ORACLE_TEST_DSN") and os.environ.get("ORACLE_TEST_CONFIRM_RESET") == "yes"),
        reason="set ORACLE_TEST_DSN/USER/PASSWORD and ORACLE_TEST_CONFIRM_RESET=yes to run against a test database"),
]

TABLES = ("predictions", "packages", "observations", "device_reputation")
PROCEDURES = ("most_incompatible_packages", "promote_observations")


def _drop_everything(conn):
    with conn.cursor() as cur:
        for table in TABLES:
            try:
                cur.execute(f"DROP TABLE {table} CASCADE CONSTRAINTS PURGE")
            except Exception as exc:
                if db._ora_code(exc) != 942:
                    raise
        for proc in PROCEDURES:
            try:
                cur.execute(f"DROP PROCEDURE {proc}")
            except Exception as exc:
                if db._ora_code(exc) != 4043:
                    raise


@pytest.fixture(scope="module", autouse=True)
def oracle():
    pytest.importorskip("oracledb")
    env = pytest.MonkeyPatch()
    env.setenv("ORACLE_USER", os.environ["ORACLE_TEST_USER"])
    env.setenv("ORACLE_PASSWORD", os.environ["ORACLE_TEST_PASSWORD"])
    env.setenv("ORACLE_DSN", os.environ["ORACLE_TEST_DSN"])
    db.reset()
    with db.connection() as conn:
        _drop_everything(conn)
    db.init_schema()
    load_oracle.run(load_oracle.DATA_FILE, "/nonexistent.jsonl", "/nonexistent.json")
    yield
    db.reset()
    env.undo()


def scalar(sql, binds=None):
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute(sql, binds or {})
        return cur.fetchone()[0]


def rows(sql, binds=None):
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute(sql, binds or {})
        return cur.fetchall()


# --------------------------------------------------------------------------- schema + loader

class TestSchemaAndLoader:
    def test_all_tables_and_valid_procedures_exist(self):
        tables = {r[0] for r in rows("SELECT table_name FROM user_tables")}
        assert {t.upper() for t in TABLES} <= tables
        procs = dict(rows("SELECT object_name, status FROM user_objects WHERE object_type = 'PROCEDURE'"))
        assert procs == {"MOST_INCOMPATIBLE_PACKAGES": "VALID", "PROMOTE_OBSERVATIONS": "VALID"}

    def test_no_plsql_compile_errors(self):
        with db.connection() as conn:
            assert db.compile_errors(conn) == []

    def test_init_can_be_run_again(self):
        assert all(r["applied"] + r["already_present"] > 0 for r in db.init_schema())

    def test_loaded_rows_match_data_json(self):
        import json
        data = json.load(open(load_oracle.DATA_FILE, encoding="utf-8"))
        assert scalar("SELECT COUNT(*) FROM packages") == len(data)
        assert scalar("SELECT SUM(is_compatible) FROM packages") == sum(1 for r in data if r["install_success"] and r["import_success"])
        assert scalar("SELECT COUNT(DISTINCT name_canon) FROM packages") == len({r["package"] for r in data})
        assert scalar("SELECT COUNT(error_log_snippet) FROM packages") == sum(1 for r in data if r["error_log_snippet"])

    def test_loading_twice_changes_nothing(self):
        before = scalar("SELECT COUNT(*) FROM packages")
        summary = load_oracle.run(load_oracle.DATA_FILE, "/nonexistent.jsonl", "/nonexistent.json")
        assert summary["packages"]["inserted"] == 0
        assert scalar("SELECT COUNT(*) FROM packages") == before

    @pytest.mark.parametrize("sql, code", [
        # duplicate natural key
        ("INSERT INTO packages (row_key, name, name_canon, version, python_version, platform_key, install_success, import_success, error_type) "
         "SELECT row_key, name, name_canon, version, python_version, platform_key, install_success, import_success, error_type FROM packages WHERE ROWNUM = 1", 1),
        # import succeeded without install
        ("INSERT INTO packages (row_key, name, name_canon, version, python_version, platform_key, install_success, import_success, error_type) "
         "VALUES ('k1', 'n', 'n', '1', '3.12', 'linux_x86_64', 0, 1, 'none')", 2290),
        # outcome must be success or fail
        ("INSERT INTO observations (observation_id, name, name_canon, version, python_version, outcome, device_id_hash, observed_via, received_at) "
         "VALUES ('o1', 'n', 'n', '1', '3.12', 'maybe', 'd', 'auto', SYSTIMESTAMP)", 2290),
        # a package row may only point at an observation that exists
        ("INSERT INTO packages (row_key, name, name_canon, version, python_version, platform_key, install_success, import_success, error_type, observation_id) "
         "VALUES ('k2', 'n', 'n', '1', '3.12', 'linux_x86_64', 1, 1, 'none', 'no-such-observation')", 2291),
        # confidence is a probability
        ("INSERT INTO predictions (name, name_canon, version, python_version, platform_key, is_compatible, confidence) "
         "VALUES ('n', 'n', '1', '3.12', 'linux_x86_64', 1, 1.5)", 2290),
    ])
    def test_constraints_are_enforced(self, sql, code):
        with db.connection() as conn, conn.cursor() as cur:
            with pytest.raises(Exception) as exc:
                cur.execute(sql)
            conn.rollback()
        assert db._ora_code(exc.value) == code


# --------------------------------------------------------------------------- most_incompatible_packages

class TestMostIncompatible:
    def test_matches_the_json_fallback_exactly_on_the_real_data(self):
        checked = nonempty = 0
        for etype in (None, "no_wheel", "build_error", "import_error", "abi_mismatch", "timeout", "unknown_error"):
            for plat in (None, "darwin_x86_64", "linux_x86_64", "win_amd64"):
                for limit in (1, 3, 10, 100):
                    oracle_rows = db.most_incompatible(etype, plat, limit)
                    assert oracle_rows == json_fallback.most_incompatible(etype, plat, limit), (etype, plat, limit)
                    checked += 1
                    nonempty += bool(oracle_rows)
        assert checked == 112 and nonempty > 30

    def test_known_answer(self):
        top = db.most_incompatible("build_error", None, 1)[0]
        assert (top["package"], top["failures"], top["total_tests"], top["rank_in_type"]) == ("pyyaml", 12, 29, 1)

    def test_none_is_never_a_failure_type(self):
        assert all(r["error_type"] != "none" for r in db.most_incompatible(None, None, 100))


# --------------------------------------------------------------------------- promote_observations

def _rec(pkg, ver, dev, outcome="success", err=None, plat="linux_x86_64", osn="linux", arch="x86_64", age_s=0):
    ts = (datetime.now(timezone.utc) - timedelta(seconds=age_s)).isoformat(timespec="seconds")
    return {"id": str(uuid.uuid4()), "package": pkg, "version": ver, "python_version": "3.12", "os": osn,
            "arch": arch, "platform_key": plat, "outcome": outcome, "error_type": err, "device_id_hash": dev,
            "observed_via": "auto", "received_at": ts, "promoted": False, "promoted_at": None}


def stub_live(name, version, platform_key, python_version):
    if name.startswith("totally-fake"):
        return {"exists": False, "reason": "version_not_found"}
    if name == "pywin32":
        return {"exists": True, "wheel_available": False, "sdist_available": False}
    return {"exists": True, "wheel_available": True, "sdist_available": False}


SCENARIOS = {
    "lone report, no reputation":            [_rec("requests", "2.32.5", "devA")],
    "two devices agree on a failure":        [_rec("torch", "2.8.0", "devB", "fail", "build_error"), _rec("torch", "2.8.0", "devC", "fail", None)],
    "platform never mapped":                 [_rec("somepkg", "1.0.0", "devE", plat=None, osn="freebsd")],
    "version not on PyPI":                   [_rec("totally-fake-package-xyz-123", "99.99.99", "devF")],
    "success but PyPI has no build":         [_rec("pywin32", "308", "devTrusted2")],
    "device flooding (15 in the window)":    [_rec("requests", "2.31.0", "floodDev") for _ in range(15)],
    "honest device next to the flood":       [_rec("requests", "2.31.0", "legitDev")],
    "trusted device, alone":                 [_rec("click", "8.3.1", "devTrusted")],
    "failure reported with error 'none'":    [_rec("urllib3", "2.0.0", "devH1", "fail", "none"), _rec("urllib3", "2.0.0", "devH2", "fail", "import_error")],
    "flood older than the window":           [_rec("certifi", "2024.2.2", "oldDev", age_s=172800) for _ in range(15)] + [_rec("certifi", "2024.2.2", "devZ")],
}
SAME_AS_JSON_PATH = [k for k in SCENARIOS]          # every scenario above must agree with promote_observations.py
CASE_AGREEMENT = {"Requests/requests from two devices": [_rec("Idna", "3.7", "devX"), _rec("idna", "3.7", "devY")]}


@pytest.fixture
def seeded():
    """Empty promotion state, then the scenarios inserted through the real db.insert_observation."""
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM packages WHERE source = 'crowd'")
        cur.execute("DELETE FROM observations")
        cur.execute("DELETE FROM device_reputation")
        cur.execute("INSERT INTO device_reputation (device_id_hash, score) VALUES ('devTrusted', 5)")
        cur.execute("INSERT INTO device_reputation (device_id_hash, score) VALUES ('devTrusted2', 99)")
        conn.commit()
    by_label = {k: [dict(r, id=str(uuid.uuid4())) for r in v] for k, v in {**SCENARIOS, **CASE_AGREEMENT}.items()}
    for recs in by_label.values():
        for r in recs:
            db.insert_observation(r)
    return by_label


def promoted_ids():
    return {r[0] for r in rows("SELECT observation_id FROM observations WHERE promoted = 1")}


class TestPromotion:
    def test_dry_run_reports_but_writes_nothing(self, seeded):
        result = db.promote_observations(dry_run=True, live_check=stub_live)
        assert result["dry_run"] is True and result["promoted"] > 0
        assert scalar("SELECT COUNT(*) FROM observations WHERE promoted = 1") == 0
        assert scalar("SELECT COUNT(*) FROM packages WHERE source = 'crowd'") == 0
        assert scalar("SELECT SUM(score) FROM device_reputation") == 104          # untouched: 5 + 99

    def test_decisions_match_the_json_path_on_every_scenario(self, seeded):
        db.promote_observations(live_check=stub_live)
        oracle_promoted = promoted_ids()
        records = [r for label in SAME_AS_JSON_PATH for r in seeded[label]]
        py_promotable, _ = json_path.find_promotable(
            records, {"devTrusted": 5, "devTrusted2": 99}, live_check=stub_live, now=datetime.now(timezone.utc))
        assert oracle_promoted & {r["id"] for r in records} == {r["id"] for r, _ in py_promotable}

    @pytest.mark.parametrize("label, expected", [
        ("lone report, no reputation", 0), ("two devices agree on a failure", 2), ("platform never mapped", 0),
        ("version not on PyPI", 0), ("success but PyPI has no build", 0), ("device flooding (15 in the window)", 0),
        ("honest device next to the flood", 0), ("trusted device, alone", 1),
        ("failure reported with error 'none'", 2), ("flood older than the window", 16),
    ])
    def test_expected_number_promoted_per_scenario(self, seeded, label, expected):
        db.promote_observations(live_check=stub_live)
        assert len({r["id"] for r in seeded[label]} & promoted_ids()) == expected

    def test_skip_reasons_say_why(self, seeded):
        db.promote_observations(live_check=stub_live)
        reason = lambda label: rows("SELECT skip_reason FROM observations WHERE observation_id = :i",
                                    {"i": seeded[label][0]["id"]})[0][0]
        assert "insufficient trust" in reason("lone report, no reputation")
        assert "platform_key unresolved" in reason("platform never mapped")
        assert "did not confirm existence: version_not_found" in reason("version not on PyPI")
        assert "no wheel or sdist for linux_x86_64" in reason("success but PyPI has no build")
        assert "rate-limited" in reason("device flooding (15 in the window)")
        assert "insufficient trust" in reason("honest device next to the flood")    # the flood doesn't corroborate it

    def test_promoted_rows_land_in_packages_in_datajson_shape(self, seeded):
        db.promote_observations(live_check=stub_live)
        got = {(r[0], r[5]): r for r in rows(
            "SELECT name, version, install_success, import_success, source, error_type, error_log_snippet, observation_id "
            "FROM packages WHERE source = 'crowd' AND name IN ('torch', 'urllib3', 'click')")}
        # (name, error_type) -> row
        assert got[("click", "none")][2:5] == (1, 1, "crowd") and got[("click", "none")][6] is None
        assert got[("torch", "build_error")][2:4] == (0, 0)
        assert got[("torch", "unknown_error")][6] == "[crowd-reported] error_type=unknown_error"   # no error type given
        assert got[("urllib3", "import_error")][2:4] == (1, 0)                                     # install ok, import failed
        # a failure reported with error_type 'none' must NOT become a compatible row (the JSON path's quirk)
        assert got[("urllib3", "unknown_error")][2:4] == (0, 0)
        assert all(r[7] for r in got.values())                                                     # linked to its observation

    def test_reputation_grows_by_one_per_promoted_row(self, seeded):
        db.promote_observations(live_check=stub_live)
        scores = dict(rows("SELECT device_id_hash, score FROM device_reputation"))
        assert scores["devTrusted"] == 6 and scores["devTrusted2"] == 99 and scores["oldDev"] == 15
        assert scores["devB"] == 1 and "floodDev" not in scores

    def test_running_again_promotes_nothing_more(self, seeded):
        first = db.promote_observations(live_check=stub_live)
        second = db.promote_observations(live_check=stub_live)
        assert first["promoted"] > 0 and second["promoted"] == 0
        assert second["corroborated"] == 0                               # PyPI verdicts were cached
        assert scalar("SELECT COUNT(*) FROM packages WHERE source = 'crowd'") == first["promoted"]

    def test_names_that_differ_only_in_case_corroborate_each_other(self, seeded):
        db.promote_observations(live_check=stub_live)
        ids = {r["id"] for r in seeded["Requests/requests from two devices"]}
        assert ids <= promoted_ids()       # an intended improvement over the JSON path, which groups by raw name

    def test_a_pending_observation_with_no_pypi_verdict_is_never_promoted(self, seeded):
        db.promote_observations(corroborate=False)          # procedure only: nothing was checked against PyPI
        assert promoted_ids() == set()
        lone = seeded["trusted device, alone"][0]["id"]       # a row that would otherwise be promoted (reputation 5)
        reason = rows("SELECT skip_reason FROM observations WHERE observation_id = :i", {"i": lone})[0][0]
        assert "did not confirm existence" in reason


# --------------------------------------------------------------------------- endpoints on the real database

class FakeModel:
    MODEL_VERSION = "1.0.0"

    def predict(self, package, version, python_version, platform="darwin_x86_64"):
        return {"package": package, "version": version, "python_version": python_version, "platform": platform,
                "is_compatible": False, "confidence": 0.8123, "predicted_error_type": "no_wheel",
                "is_known_package": False, "is_known_platform": True, "is_known_version": False, "reliability": "low"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_server, "model", FakeModel())
    api_server.app.config["TESTING"] = True
    return api_server.app.test_client()


class TestEndpointsAgainstOracle:
    def test_predict_is_logged(self, client):
        before = scalar("SELECT COUNT(*) FROM predictions")
        r = client.post("/api/predict", json={"package": "Some_Pkg", "version": "1.0", "python_version": "3.12",
                                              "platform": "linux_x86_64"})
        assert r.status_code == 200
        assert scalar("SELECT COUNT(*) FROM predictions") == before + 1
        row = rows("SELECT name, name_canon, is_compatible, confidence, predicted_error_type, is_known_package, "
                   "reliability, model_version, created_at FROM predictions ORDER BY prediction_id DESC")[0]
        assert row[:8] == ("Some_Pkg", "some-pkg", 0, 0.8123, "no_wheel", 0, "low", "1.0.0")
        assert abs((datetime.now(timezone.utc).replace(tzinfo=None) - row[8]).total_seconds()) < 60   # created_at is UTC

    def test_most_incompatible_endpoint_uses_the_procedure(self, client):
        body = client.get("/api/most-incompatible?error_type=no_wheel&limit=2").get_json()
        assert body["source"] == "oracle" and [r["package"] for r in body["results"]] == ["numpy", "scipy"]

    def test_observation_then_admin_promotion_round_trip(self, client, monkeypatch, seeded):
        monkeypatch.setenv("ADMIN_TOKEN", "tok")
        monkeypatch.setattr("live_verify.check_platform_wheel", stub_live)      # no real PyPI calls in a test
        body = {"package": "rich", "version": "13.0.0", "python_version": "3.12", "platform": "linux", "arch": "x86_64",
                "outcome": "success", "device_id_hash": "rt1", "observed_via": "auto"}
        a = client.post("/api/observations", json=body).get_json()
        b = client.post("/api/observations", json={**body, "device_id_hash": "rt2"}).get_json()
        assert a["stored_in"] == b["stored_in"] == "oracle"
        denied = client.post("/api/observations/promote")
        assert denied.status_code == 401
        done = client.post("/api/observations/promote", headers={"X-Admin-Token": "tok"}).get_json()
        assert done["source"] == "oracle" and done["promoted"] >= 2
        assert {a["id"], b["id"]} <= promoted_ids()
        assert scalar("SELECT COUNT(*) FROM packages WHERE source = 'crowd' AND name = 'rich'") == 2
