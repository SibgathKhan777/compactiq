"""Good pins must not be flagged or changed."""

import pytest

import live_verify
import validate
from explain import explain_package_result, suggest_correction


class Model:
    """Knows nothing about the package unless told otherwise."""

    def __init__(self, known=False, compatible=True, known_platform=True):
        self.known, self.compatible, self.known_platform = known, compatible, known_platform

    def predict(self, package, version, python_version, platform):
        return {"package": package, "version": version, "python_version": python_version,
                "platform": platform, "is_compatible": self.compatible, "confidence": 0.8,
                "predicted_error_type": "none", "is_known_package": self.known,
                "is_known_platform": self.known_platform, "is_known_version": self.known}

    def recommend(self, *args, **kwargs):
        return []


def pypi(monkeypatch, releases):
    """releases: {version: [(filename, requires_python)]}"""

    def files(entries):
        return [{"filename": name, "requires_python": requires, "yanked": False,
                 "packagetype": "sdist" if name.endswith(".tar.gz") else "bdist_wheel"}
                for name, requires in entries]

    def fetch(url, timeout=6):
        parts = url.split("/pypi/")[1].split("/")
        if len(parts) == 2:
            return {"info": {"version": max(releases)},
                    "releases": {v: files(e) for v, e in releases.items()}}, None
        if parts[1] not in releases:
            return None, "not_found"
        entries = releases[parts[1]]
        return {"info": {"requires_dist": [], "requires_python": entries[0][1]}, "urls": files(entries)}, None

    monkeypatch.setattr(live_verify, "_fetch_json", fetch)


def pure(version, requires=None):
    return [(f"pkg-{version}-py3-none-any.whl", requires)]


@pytest.mark.parametrize("filename, platform, python, fits", [
    ("cryptography-42.0.0-cp37-abi3-macosx_10_12_x86_64.whl", "darwin_x86_64", "3.12", True),
    ("cryptography-42.0.0-cp39-abi3-macosx_10_12_x86_64.whl", "darwin_x86_64", "3.8", False),
    ("numpy-2.5.5-cp312-cp312-win_amd64.whl", "win_amd64", "3.12", True),
    ("numpy-2.5.5-cp312-cp312-win_amd64.whl", "win_amd64", "3.11", False),
    ("numpy-2.5.5-cp313-cp313t-win_amd64.whl", "win_amd64", "3.13", False),
    ("Flask_Cors-4.0.0-py2.py3-none-any.whl", "linux_x86_64", "3.12", True),
    ("x-1.0-py39-none-any.whl", "linux_x86_64", "3.12", True),
    ("x-1.0-py2-none-any.whl", "linux_x86_64", "3.12", False),
    ("x-1.0-cp312-cp312-macosx_11_0_arm64.whl", "darwin_x86_64", "3.12", False),
    ("not-a-wheel.whl", "linux_x86_64", "3.12", False),
])
def test_wheel_fits(filename, platform, python, fits):
    assert live_verify.wheel_fits(filename, platform, python) is fits


def test_a_package_the_model_never_saw_is_left_alone(monkeypatch):
    pypi(monkeypatch, {"4.0.0": pure("4.0.0"), "6.0.5": pure("6.0.5")})
    result = validate.validate_install_code(
        "pip install pkg==4.0.0", python_version="3.12", platform="win_amd64",
        model=Model(known_platform=False), use_llm=False)
    assert not result["changed"] and result["fully_resolved"]
    assert result["packages"][0]["notes"]


def test_model_doubt_on_an_unseen_platform_is_a_note(monkeypatch):
    live = {"exists": True, "wheel_available": True, "sdist_available": True}
    model = Model(known=True, compatible=False, known_platform=False)
    verdict = explain_package_result(model.predict("pkg", "1.0", "3.12", "win_amd64"), live, [])
    assert verdict["is_clean"] and len(verdict["notes"]) == 2


def test_model_failure_on_what_it_trained_on_still_counts():
    live = {"exists": True, "wheel_available": True, "sdist_available": True}
    model = Model(known=True, compatible=False)
    assert not explain_package_result(model.predict("pkg", "1.0", "3.12", "darwin_x86_64"), live, [])["is_clean"]


@pytest.mark.parametrize("requested, expected", [
    ("1.21.0", "1.26.4"),  # nearest line up, at its latest patch; not the newest major
    ("9.9.9", "2.4.2"),    # nothing above, so the closest below
])
def test_correction_is_the_nearest_release(monkeypatch, requested, expected):
    pypi(monkeypatch, {"1.21.0": [("pkg-1.21.0.tar.gz", None)], "1.26.0": pure("1.26.0"),
                       "1.26.4": pure("1.26.4"), "2.4.2": pure("2.4.2"),
                       "2.5.0": pure("2.5.0", ">=3.13")})
    correction = suggest_correction(Model(), "pkg", "3.12", "linux_x86_64",
                                    live_check_fn=live_verify.check_platform_wheel, requested_version=requested)
    assert correction["version"] == expected


def test_requires_python_is_honoured(monkeypatch):
    pypi(monkeypatch, {"1.0": pure("1.0"), "2.0": pure("2.0", ">=3.12")})
    result = validate.validate_install_code(
        "pip install pkg==2.0", python_version="3.9", platform="darwin_x86_64", model=Model(), use_llm=False)
    assert result["corrected_code"] == "pip install pkg==1.0"
    assert "requires Python >=3.12" in result["packages"][0]["explanation"]


def test_nothing_is_changed_when_pypi_is_unreachable(monkeypatch):
    monkeypatch.setattr(live_verify, "_fetch_json", lambda url, timeout=6: (None, "network_error"))
    result = validate.validate_install_code(
        "pip install pkg==1.0", python_version="3.12", platform="darwin_x86_64", model=Model(), use_llm=False)
    assert not result["changed"] and not result["fully_resolved"]


def test_a_source_only_package_is_not_swapped_for_another_source_release(monkeypatch):
    pypi(monkeypatch, {"1.0": [("pkg-1.0.tar.gz", None)], "2.0": [("pkg-2.0.tar.gz", None)]})
    result = validate.validate_install_code(
        "pip install pkg==1.0", python_version="3.12", platform="darwin_x86_64", model=Model(), use_llm=False)
    assert not result["changed"] and not result["fully_resolved"]
