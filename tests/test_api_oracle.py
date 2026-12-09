"""The Flask endpoints that touch the Oracle layer, with a stub model and (where needed) a fake driver."""
import json

import pytest

import api_server
import db
import json_fallback
from tests.fakes import FakeConnection


class FakeModel:
    MODEL_VERSION = "9.9.9"

    def predict(self, package, version, python_version, platform="darwin_x86_64"):
        return {"package": package, "version": version, "python_version": python_version, "platform": platform,
                "is_compatible": True, "confidence": 0.9321, "compatibility_probability": 0.9321,
                "predicted_error_type": "none", "is_known_package": True, "is_known_platform": True,
                "is_known_version": True, "reliability": "high"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_server, "model", FakeModel())
    api_server.app.config["TESTING"] = True
    return api_server.app.test_client()


PREDICT_BODY = {"package": "requests", "version": "2.32.5", "python_version": "3.12", "platform": "linux_x86_64"}
OBS_BODY = {"package": "torch", "version": "2.8.0", "python_version": "3.12", "platform": "linux", "arch": "x86_64",
            "outcome": "fail", "error_type": "build_error", "device_id_hash": "dev-1", "observed_via": "auto"}


def failing(exc):
    def _raise(*a, **k):
        raise exc
    return _raise


# --------------------------------------------------------------------------- /api/predict

class TestPredictLogging:
    def test_works_exactly_as_before_without_oracle(self, client, fake_driver):
        r = client.post("/api/predict", json=PREDICT_BODY)
        assert r.status_code == 200 and r.get_json()["confidence"] == 0.9321
        assert fake_driver.create_pool_calls == []

    def test_every_result_is_logged_to_predictions(self, client, fake_driver, oracle_env):
        r = client.post("/api/predict", json=PREDICT_BODY)
        assert r.status_code == 200
        (_, sql, binds), = fake_driver.last_connection.statements()
        assert sql.startswith("INSERT INTO predictions")
        assert binds["name_canon"] == "requests" and binds["platform_key"] == "linux_x86_64"
        assert binds["confidence"] == 0.9321 and binds["model_version"] == "9.9.9"
        assert fake_driver.last_connection.commits == 1

    def test_two_requests_make_two_rows(self, client, fake_driver, oracle_env):
        client.post("/api/predict", json=PREDICT_BODY)
        client.post("/api/predict", json={**PREDICT_BODY, "package": "boto3"})
        inserts = [c for conn in fake_driver.connections for c in conn.statements()]
        assert [c[2]["name"] for c in inserts] == ["requests", "boto3"]

    def test_database_down_never_breaks_the_response_and_is_not_retried_every_time(self, client, fake_driver, oracle_env):
        fake_driver.fail_create = ConnectionRefusedError("down")
        first = client.post("/api/predict", json=PREDICT_BODY)
        second = client.post("/api/predict", json=PREDICT_BODY)
        assert first.status_code == second.status_code == 200
        assert first.get_json() == second.get_json()
        assert len(fake_driver.create_pool_calls) == 1          # the cooldown stopped the 2nd attempt

    def test_sql_error_never_breaks_the_response(self, client, fake_driver, oracle_env):
        from tests.fakes import FakeDatabaseError
        fake_driver.connection_factory = lambda: FakeConnection().on("INSERT", raises=FakeDatabaseError(1))
        assert client.post("/api/predict", json=PREDICT_BODY).status_code == 200

    def test_even_a_buggy_logger_cannot_break_the_response(self, client, monkeypatch):
        monkeypatch.setattr(api_server.db, "log_prediction", failing(RuntimeError("bug")))
        assert client.post("/api/predict", json=PREDICT_BODY).status_code == 200

    def test_rejected_requests_are_not_logged(self, client, monkeypatch):
        calls = []
        monkeypatch.setattr(api_server.db, "log_prediction", lambda *a, **k: calls.append(a))
        assert client.post("/api/predict", json={"package": "x"}).status_code == 400
        assert client.post("/api/predict", data="not json", content_type="text/plain").status_code in (400, 415)
        assert calls == []


# --------------------------------------------------------------------------- /api/most-incompatible

def sample_rows():
    def r(pkg, etype, ok=False, plat="darwin_x86_64", v="1"):
        return {"package": pkg, "version": v, "python_version": "3.12", "platform": plat,
                "install_success": ok, "import_success": ok, "error_type": "none" if ok else etype,
                "error_log_snippet": "", "timestamp": "2026-01-01T00:00:00"}
    return ([r("numpy", "no_wheel", v=str(i)) for i in range(3)] + [r("numpy", "none", ok=True, v="ok")]
            + [r("scipy", "no_wheel")] + [r("pyyaml", "build_error")])


@pytest.fixture
def json_rows(monkeypatch):
    monkeypatch.setattr(json_fallback, "load_rows", lambda path=None: sample_rows())


class TestMostIncompatible:
    def test_json_source_when_oracle_is_not_configured(self, client, json_rows):
        body = client.get("/api/most-incompatible").get_json()
        assert body["source"] == "json" and "oracle_unavailable" not in body
        assert [(r["error_type"], r["package"]) for r in body["results"]] == [
            ("build_error", "pyyaml"), ("no_wheel", "numpy"), ("no_wheel", "scipy")]
        assert body["count"] == 3 and body["limit"] == 10

    def test_filters_and_limit(self, client, json_rows):
        body = client.get("/api/most-incompatible?error_type=no_wheel&limit=1").get_json()
        assert [r["package"] for r in body["results"]] == ["numpy"]
        assert body["error_type"] == "no_wheel" and body["limit"] == 1

    def test_empty_parameters_mean_no_filter(self, client, json_rows):
        a = client.get("/api/most-incompatible?error_type=&platform_key=").get_json()
        b = client.get("/api/most-incompatible").get_json()
        assert a["results"] == b["results"] and a["error_type"] is None

    @pytest.mark.parametrize("query", ["limit=0", "limit=101", "limit=abc", "error_type=none",
                                       "error_type=" + "x" * 40, "platform_key=" + "y" * 40])
    def test_bad_parameters_are_rejected(self, client, json_rows, query):
        r = client.get("/api/most-incompatible?" + query)
        assert r.status_code == 400 and "error" in r.get_json()

    def test_uses_the_oracle_procedure_when_configured(self, client, oracle_env, monkeypatch):
        seen = {}
        rows = [{"error_type": "no_wheel", "package": "numpy", "display_name": "numpy", "failures": 14,
                 "total_tests": 29, "failure_rate": 0.4828, "rank_in_type": 1}]

        def fake(error_type, platform_key, limit):
            seen.update(args=(error_type, platform_key, limit))
            return rows
        monkeypatch.setattr(api_server.db, "most_incompatible", fake)
        body = client.get("/api/most-incompatible?error_type=no_wheel&platform_key=linux_x86_64&limit=5").get_json()
        assert body["source"] == "oracle" and body["results"] == rows
        assert seen["args"] == ("no_wheel", "linux_x86_64", 5)

    def test_falls_back_to_json_without_leaking_connection_details(self, client, oracle_env, json_rows, monkeypatch):
        monkeypatch.setattr(api_server.db, "most_incompatible",
                            failing(db.DbUnavailable("DPY-6005: cannot connect to secret-host.internal:1521")))
        r = client.get("/api/most-incompatible")
        body = r.get_json()
        assert r.status_code == 200 and body["source"] == "json" and body["oracle_unavailable"] is True
        assert body["count"] == 3
        assert "secret-host" not in r.get_data(as_text=True)

    def test_a_sql_error_also_falls_back(self, client, oracle_env, json_rows, monkeypatch):
        monkeypatch.setattr(api_server.db, "most_incompatible", failing(RuntimeError("ORA-06550")))
        assert client.get("/api/most-incompatible").get_json()["source"] == "json"


# --------------------------------------------------------------------------- /api/observations

class TestObservationStorage:
    @pytest.fixture
    def jsonl(self, monkeypatch):
        stored = []
        monkeypatch.setattr(api_server, "append_observation", lambda record, *a, **k: stored.append(record))
        return stored

    def test_jsonl_without_oracle(self, client, jsonl):
        r = client.post("/api/observations", json=OBS_BODY)
        body = r.get_json()
        assert r.status_code == 201 and body["stored_in"] == "jsonl" and body["platform_key"] == "linux_x86_64"
        assert [rec["id"] for rec in jsonl] == [body["id"]]

    def test_oracle_when_configured_and_not_jsonl(self, client, jsonl, oracle_env, monkeypatch):
        inserted = []
        monkeypatch.setattr(api_server.db, "insert_observation", inserted.append)
        body = client.post("/api/observations", json=OBS_BODY).get_json()
        assert body["stored_in"] == "oracle" and [r["id"] for r in inserted] == [body["id"]]
        assert jsonl == []

    def test_oracle_failure_falls_back_to_jsonl_so_nothing_is_lost(self, client, jsonl, oracle_env, monkeypatch):
        monkeypatch.setattr(api_server.db, "insert_observation", failing(db.DbUnavailable("down")))
        r = client.post("/api/observations", json=OBS_BODY)
        assert r.status_code == 201 and r.get_json()["stored_in"] == "jsonl" and len(jsonl) == 1

    def test_a_row_written_through_the_real_db_module(self, client, jsonl, fake_driver, oracle_env):
        body = client.post("/api/observations", json=OBS_BODY).get_json()
        (_, sql, binds), = fake_driver.last_connection.statements()
        assert sql.startswith("INSERT INTO observations") and binds["observation_id"] == body["id"]
        assert binds["name_canon"] == "torch" and binds["platform_key"] == "linux_x86_64" and jsonl == []

    def test_invalid_submissions_store_nothing_anywhere(self, client, jsonl, oracle_env, monkeypatch):
        inserted = []
        monkeypatch.setattr(api_server.db, "insert_observation", inserted.append)
        r = client.post("/api/observations", json={**OBS_BODY, "observed_via": "manual"})
        assert r.status_code == 400 and jsonl == [] and inserted == []


# --------------------------------------------------------------------------- /api/observations/promote

class TestPromoteEndpoint:
    URL = "/api/observations/promote"

    def test_disabled_until_an_admin_token_is_configured(self, client):
        assert client.post(self.URL, headers={"X-Admin-Token": "anything"}).status_code == 503

    def test_wrong_or_missing_token_is_refused(self, client, monkeypatch):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        assert client.post(self.URL).status_code == 401
        assert client.post(self.URL, headers={"X-Admin-Token": "nope"}).status_code == 401

    def test_a_refused_request_never_touches_the_data(self, client, monkeypatch, oracle_env):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        calls = []
        monkeypatch.setattr(api_server.db, "promote_observations", lambda **k: calls.append(k))
        monkeypatch.setattr(api_server.json_promotion, "promote", lambda **k: calls.append(k))
        client.post(self.URL, headers={"X-Admin-Token": "wrong"})
        assert calls == []

    def test_oracle_path(self, client, monkeypatch, oracle_env):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        seen = {}

        def fake(dry_run):
            seen["dry_run"] = dry_run
            return {"promoted": 3, "skipped": 5, "dry_run": dry_run, "corroborated": 2}
        monkeypatch.setattr(api_server.db, "promote_observations", fake)
        body = client.post(self.URL, headers={"X-Admin-Token": "letmein"}, json={"dry_run": True}).get_json()
        assert body == {"source": "oracle", "promoted": 3, "skipped": 5, "dry_run": True, "corroborated": 2}
        assert seen["dry_run"] is True

    def test_defaults_to_a_real_run_when_no_body_is_sent(self, client, monkeypatch, oracle_env):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        seen = {}
        monkeypatch.setattr(api_server.db, "promote_observations",
                            lambda dry_run: seen.update(dry_run=dry_run) or {"promoted": 0, "skipped": 0, "dry_run": dry_run, "corroborated": 0})
        client.post(self.URL, headers={"X-Admin-Token": "letmein"})
        assert seen["dry_run"] is False

    def test_json_path_without_oracle(self, client, monkeypatch):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        monkeypatch.setattr(api_server.json_promotion, "promote", lambda **k: {"promoted": 2, "skipped": 1})
        body = client.post(self.URL, headers={"X-Admin-Token": "letmein"}).get_json()
        assert body == {"source": "json", "promoted": 2, "skipped": 1, "dry_run": False}

    def test_json_dry_run_reports_the_would_be_count_as_promoted(self, client, monkeypatch):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        monkeypatch.setattr(api_server.json_promotion, "promote",
                            lambda **k: {"promoted": 0, "skipped": 4, "dry_run_would_promote": 3})
        body = client.post(self.URL, headers={"X-Admin-Token": "letmein"}, json={"dry_run": True}).get_json()
        assert body["promoted"] == 3 and body["dry_run"] is True

    def test_oracle_failure_falls_back_to_the_json_path(self, client, monkeypatch, oracle_env):
        monkeypatch.setenv("ADMIN_TOKEN", "letmein")
        monkeypatch.setattr(api_server.db, "promote_observations", failing(db.DbUnavailable("down")))
        monkeypatch.setattr(api_server.json_promotion, "promote", lambda **k: {"promoted": 1, "skipped": 0})
        body = client.post(self.URL, headers={"X-Admin-Token": "letmein"}).get_json()
        assert body["source"] == "json" and body["oracle_unavailable"] is True and body["promoted"] == 1


# --------------------------------------------------------------------------- /api/health

class TestHealth:
    def test_reports_oracle_state_without_connecting_or_leaking(self, client, fake_driver, oracle_env):
        body = client.get("/api/health").get_json()
        assert body["status"] == "ok" and body["model_loaded"] is True
        assert body["oracle"] == {"configured": True, "in_cooldown": False, "cooldown_seconds_left": 0}
        assert fake_driver.create_pool_calls == [] and "s3cret-pw" not in json.dumps(body)

    def test_unconfigured(self, client):
        assert client.get("/api/health").get_json()["oracle"]["configured"] is False
