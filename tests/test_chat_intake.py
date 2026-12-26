"""Chat message reading and repository checks. No network: PyPI and git are faked."""

import os
import subprocess

import pytest

import chat_intake
from chat_intake import (check_repo, detect_platform, detect_python_version, extract_requirements,
                         find_repo, interpret, read_requirement_lines, resolve_version)

KNOWN = {"numpy", "flask", "pandas", "requests", "click", "rich", "build"}


def release(requires_python=None, yanked=False):
    return [{"requires_python": requires_python, "yanked": yanked}]


def fake_pypi(url):
    name = url.split("/pypi/")[1].split("/")[0]
    catalog = {
        "numpy": {"1.21.0": release(), "1.26.4": release(">=3.9"), "2.0.2": release(">=3.9"),
                  "2.4.2": release(">=3.11"), "2.5.0rc1": release(), "2.3.0": release(yanked=True)},
        "flask": {"3.0.0": release(), "3.1.0": release()},
    }
    if name not in catalog:
        return None, "not_found"
    return {"releases": catalog[name]}, None


def names(message):
    return [(n, s) for n, s, _ in extract_requirements(message, KNOWN)]


@pytest.mark.parametrize("message, expected", [
    ("pip install numpy==1.21.0", [("numpy", "==1.21.0")]),
    ("pip install numpy flask", [("numpy", ""), ("flask", "")]),
    ("pip install numpy==1.21.0 flask", [("numpy", "==1.21.0"), ("flask", "")]),
    ("pip install -r requirements.txt", []),
    ("numpy>=1.21,<2", [("numpy", ">=1.21,<2")]),
    ("numpy", [("numpy", "")]),
    ("numpy, pandas and flask", [("numpy", ""), ("pandas", ""), ("flask", "")]),
    ("will numpy work on windows?", [("numpy", "")]),
    ("pip install somethingnew", [("somethingnew", "")]),
    ("will it work with python>=3.9", []),
    ("will pip install pywin32==308 work when I deploy on linux?", [("pywin32", "==308")]),
    ("pip install boto3==1.42.49 pywin32==308 -- will this work?", [("boto3", "==1.42.49"), ("pywin32", "==308")]),
    ("pip install torch==2.8.0 quickly", [("torch", "==2.8.0")]),
    ("pip install flask==3.0.0 numpy", [("flask", "==3.0.0"), ("numpy", "")]),
    ("pip install somethingnew on windows", [("somethingnew", "")]),
    ("pip install somethingnew anotherone", [("somethingnew", ""), ("anotherone", "")]),
    ("can I pip install it?", []),
])
def test_extract_requirements(message, expected):
    assert names(message) == expected


@pytest.mark.parametrize("message", [
    "I'm building a web scraper",
    "I need help, this is a rich web app",
    "does it work when I click the button and build it",
    "hello",
])
def test_ordinary_sentences_name_no_package(message):
    assert names(message) == []


@pytest.mark.parametrize("message, repo", [
    ("https://github.com/psf/requests", "psf/requests"),
    ("please check https://github.com/psf/requests.git.", "psf/requests"),
    ("git@github.com:psf/requests.git", "psf/requests"),
    ("check repo psf/requests", "psf/requests"),
    ("psf/requests", "psf/requests"),
    ("AWS/S3", None),
    ("I'm doing a data pipeline/ETL job", None),
    ("https://github.com/psf/..", None),
    ("https://example.com/psf/requests", None),
])
def test_find_repo(message, repo):
    assert find_repo(message) == repo


@pytest.mark.parametrize("message, platform", [
    ("on windows", "win_amd64"),
    ("ubuntu server", "linux_x86_64"),
    ("linux arm64", "linux_aarch64"),
    ("apple silicon", "darwin_arm64"),
    ("on my intel mac", "darwin_x86_64"),
    ("just numpy", None),
])
def test_detect_platform(message, platform):
    assert detect_platform(message) == platform


def test_detect_python_version():
    assert detect_python_version("numpy on Python 3.12 please") == "3.12"
    assert detect_python_version("numpy==3.12") is None


def test_newest_stable_release_for_this_python():
    # 2.4.2 needs 3.11, 2.5.0rc1 is a pre-release and 2.3.0 is yanked.
    assert resolve_version("numpy", "", "3.9", fake_pypi) == ("2.0.2", None)
    assert resolve_version("numpy", "", "3.12", fake_pypi) == ("2.4.2", None)
    assert resolve_version("numpy", "<2", "3.12", fake_pypi) == ("1.26.4", None)


def test_resolve_reports_why_it_failed():
    assert resolve_version("nope", "", "3.12", fake_pypi) == (None, "not on PyPI")
    version, reason = resolve_version("numpy", ">=9", "3.12", fake_pypi)
    assert version is None and ">=9" in reason


def test_exact_pins_leave_the_message_to_the_checker():
    def no_network(url):
        raise AssertionError("exact pins must not look anything up")

    result = interpret("pip install numpy==1.21.0", KNOWN, "3.12", no_network)
    assert result["only_exact"] and result["pins"] == [("numpy", "1.21.0")]


def test_bare_name_is_resolved_and_explained():
    result = interpret("pip install numpy", KNOWN, "3.9", fake_pypi)
    assert result["pins"] == [("numpy", "2.0.2")]
    assert "no version given" in result["notes"][0]


def test_requirement_lines_follow_markers_and_count_what_is_skipped():
    text = ("# comment\nnumpy>=1.21  # why\n-r other.txt\n"
            "pywin32==308; sys_platform == 'win32'\n"
            "pkg @ https://example.com/pkg.tar.gz\n")
    requirements, skipped = read_requirement_lines(text, "3.12", "linux_x86_64")
    assert [r.name for r in requirements] == ["numpy"]
    assert skipped == 2


def fake_validate(code, **kwargs):
    packages = []
    for pin in code.replace("pip install ", "").split():
        name, version = pin.split("==")
        broken = (name, version) == ("numpy", "1.21.0")
        packages.append({"package": name, "requested_version": version,
                         "corrected_version": "1.26.4" if broken else version,
                         "changed": broken, "is_clean": True, "explanation": "no wheel."})
    return {"packages": packages}


def test_check_repo_reports_changes_and_removes_the_clone():
    seen = {}

    def fake_clone(repo, destination):
        seen["dir"] = destination
        os.makedirs(destination)
        with open(os.path.join(destination, "requirements.txt"), "w") as f:
            f.write("numpy==1.21.0\nflask>=3.0\n-r more.txt\n")

    reply = check_repo("o/r", "3.12", "linux_x86_64", None, fake_validate, fake_pypi, fake_clone)
    assert "1 fine, 1 to look at" in reply
    assert "use 1.26.4 instead of 1.21.0" in reply
    assert "1 line(s) not checked" in reply
    assert not os.path.exists(seen["dir"])


def test_check_repo_does_not_call_an_unconfirmed_package_broken():
    def fake_clone(repo, destination):
        os.makedirs(destination)
        with open(os.path.join(destination, "requirements.txt"), "w") as f:
            f.write("flask==3.0.0\n")

    def unsure(code, **kwargs):
        return {"packages": [{"package": "flask", "requested_version": "3.0.0", "corrected_version": "3.0.0",
                              "changed": False, "is_clean": False, "explanation": "never seen."}]}

    reply = check_repo("o/r", "3.12", "linux_x86_64", None, unsure, fake_pypi, fake_clone)
    assert "could not confirm 3.0.0" in reply
    assert "no working version" not in reply


def test_check_repo_says_when_cloning_fails():
    def failing_clone(repo, destination):
        raise subprocess.CalledProcessError(128, "git")

    reply = check_repo("o/r", "3.12", "linux_x86_64", None, fake_validate, fake_pypi, failing_clone)
    assert "couldn't clone" in reply


def test_clone_uses_no_credentials_prompts_or_symlinks(monkeypatch):
    calls = {}
    monkeypatch.setattr(chat_intake.subprocess, "run", lambda args, **kw: calls.update(args=args, **kw))
    chat_intake.clone_repo("o/r", "/unused")
    assert "credential.helper=" in calls["args"] and "core.symlinks=false" in calls["args"]
    assert calls["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert calls["timeout"] > 0
