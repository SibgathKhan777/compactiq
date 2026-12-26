"""The checker must not answer "compatible" when it found a problem."""

import pytest

import dependency_conflicts
import validate
from app import _format_chat_reply

HOST = {"os": "Darwin", "arch": "x86_64", "python_version": "3.12", "platform_key": "darwin_x86_64"}


class FakeModel:
    def predict(self, package, version, python_version, platform):
        return {"package": package, "version": version, "python_version": python_version,
                "platform": platform, "is_compatible": True, "confidence": 0.9,
                "predicted_error_type": "none", "is_known_package": True, "is_known_platform": True}

    def recommend(self, package, python_version, platform, top_n=5):
        return [{"version": v, "is_compatible": True} for v in ("3.1.0", "2.0.0")]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr("app.describe_host", lambda profile: "test host")

    def metadata(package, version):
        requires = ["Werkzeug>=3.0.0"] if package.lower() == "flask" else []
        return {"exists": True, "requires_dist": requires}

    monkeypatch.setattr(dependency_conflicts, "check_version_exists", metadata)
    monkeypatch.setattr("live_verify.list_releases", lambda *args: releases("2.0.0", "3.0.0", "3.1.0"))


def releases(*versions):
    return [{"version": v, "wheel": True, "sdist": True} for v in versions], set(versions)


def wheels(**overrides):
    base = {"exists": True, "wheel_available": True, "sdist_available": True}
    return lambda *args: {**base, **overrides}


def no_replacement(monkeypatch):
    """Leaves every pin as it was, to reach the reply for an unchanged result."""
    monkeypatch.setattr(validate, "suggest_correction", lambda *args, **kwargs: None)


def check(code, model=None):
    result = validate.validate_install_code(code, python_version="3.12", platform="darwin_x86_64",
                                            model=model or FakeModel(), use_llm=False)
    return result, _format_chat_reply(code, HOST, result)


def test_conflict_is_applied_even_when_the_metadata_capitalises_the_name(monkeypatch):
    monkeypatch.setattr(validate.live_verify, "check_platform_wheel", wheels())
    result, reply = check("pip install flask==3.0.0 werkzeug==2.0.0")
    assert result["corrected_code"] == "pip install flask==3.0.0 werkzeug==3.0.0"
    assert "werkzeug==3.0.0" in reply and "no changes needed" not in reply


def test_a_package_that_does_not_exist_is_not_called_compatible(monkeypatch):
    missing = wheels(exists=False, wheel_available=False, sdist_available=False)
    monkeypatch.setattr(validate.live_verify, "check_platform_wheel", missing)
    no_replacement(monkeypatch)
    result, reply = check("pip install made-up-thing==1.0")
    assert not result["fully_resolved"]
    assert "not found on PyPI" in reply
    assert "compatible" not in reply.split("```")[0]


def test_unreachable_pypi_is_not_called_compatible(monkeypatch):
    monkeypatch.setattr(validate.live_verify, "check_platform_wheel", wheels(exists=None))
    no_replacement(monkeypatch)
    _, reply = check("pip install numpy==2.0.0")
    assert "couldn't check" in reply and "✅" not in reply


def test_a_package_only_the_model_doubts_stays_compatible_with_a_note(monkeypatch):
    monkeypatch.setattr(validate.live_verify, "check_platform_wheel", wheels())

    no_replacement(monkeypatch)

    class NeverSeen(FakeModel):
        def predict(self, *args):
            return {**super().predict(*args), "is_known_package": False}

    _, reply = check("pip install somethingnew==1.0", NeverSeen())
    assert "no changes needed" in reply and "rests on PyPI alone" in reply
