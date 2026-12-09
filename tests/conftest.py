import pytest

import db
from tests.fakes import FakeDriver

ORACLE_ENV = ("ORACLE_USER", "ORACLE_PASSWORD", "ORACLE_DSN", "ORACLE_WALLET_DIR",
              "ORACLE_WALLET_PASSWORD", "ORACLE_POOL_MIN", "ORACLE_POOL_MAX",
              "ORACLE_POOL_INCREMENT", "ADMIN_TOKEN")


@pytest.fixture(autouse=True)
def _isolate_oracle(request, monkeypatch):
    """Every test starts with no Oracle settings (db.py loads .env at import, so a developer's
    real credentials must never leak into a test) and a fresh pool / circuit breaker.
    Tests marked `oracle` manage their own environment."""
    if request.node.get_closest_marker("oracle"):
        yield
        return
    for name in ORACLE_ENV:
        monkeypatch.delenv(name, raising=False)
    db.reset()
    yield
    db.reset()


@pytest.fixture
def fake_driver(monkeypatch):
    """Install a FakeDriver in place of oracledb."""
    driver = FakeDriver()
    monkeypatch.setattr(db, "_driver", lambda: driver)
    return driver


@pytest.fixture
def oracle_env(monkeypatch):
    """Settings that make db.is_configured() true (no wallet)."""
    monkeypatch.setenv("ORACLE_USER", "app")
    monkeypatch.setenv("ORACLE_PASSWORD", "s3cret-pw")
    monkeypatch.setenv("ORACLE_DSN", "dbhost:1521/svc")
