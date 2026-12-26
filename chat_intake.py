"""
chat_intake.py - Turns a free-form chat message into something the checker can
validate.

The checker itself (validate.py) only reads exact `package==version` pins. This
module adds the other ways people actually ask:

  - bare names            "pip install numpy flask", "will numpy work on windows?"
  - version ranges        "numpy>=1.21", "flask~=3.0"
  - a GitHub repository   "https://github.com/owner/repo"
  - a target in words     "... on linux with python 3.12"

Names and ranges are turned into concrete versions using PyPI. A repository is
cloned into a temporary directory, read, and deleted: nothing in it is executed
and nothing is written back.
"""

import os
import re
import subprocess
import tempfile

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from fix_project_requirements import find_requirements_files
from live_verify import PYPI_JSON_URL, _fetch_json

MAX_CHAT_PACKAGES = 25
MAX_REPO_PACKAGES = 40
MAX_REPO_FILES = 5
MAX_FILE_BYTES = 100_000
CLONE_TIMEOUT_SECONDS = 60

# Catalog packages whose names are also ordinary English words. In a sentence
# they are far more likely to be the word than the package.
AMBIGUOUS_NAMES = {
    "backoff", "build", "click", "coverage", "decorator", "deprecated", "distro",
    "packaging", "referencing", "regex", "requests", "rich", "six",
}
NOT_PACKAGES = {"python", "py", "pip", "pip3"}
CHECK_INTENT_RE = re.compile(
    r"\b(install|check|work|works|compatible|compatibility|support|supports|use|using|run|runs|version|upgrade)\b"
)
STOP_WORDS = {"on", "for", "with", "in", "to", "will", "is", "does", "please", "so", "but", "then"}
SKIP_WORDS = {"and", "or", "also", "&", "plus"}
# Words that show an install command has turned back into a sentence. Several are
# real (and unrelated) PyPI projects, so they must never be read as packages.
PROSE_WORDS = STOP_WORDS | {
    "a", "an", "be", "can", "deploy", "i", "if", "it", "my", "now", "ok", "safe", "should",
    "that", "the", "this", "today", "when", "work", "works", "would",
}
PIN_MARK = "@pin@"
NOT_REPOS = {"aws/s3", "ci/cd", "pipeline/etl", "llm/agent", "and/or", "data/ml"}

_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_CLAUSE = r"(?:===|==|~=|!=|>=|<=|>|<)\s*\d[\w.*+!-]*"
SPEC_RE = re.compile(
    r"(?<![\w.-])(" + _NAME + r")(\[[\w,. -]*\])?\s*(" + _CLAUSE + r"(?:\s*,\s*" + _CLAUSE + r")*)"
)
INSTALL_RE = re.compile(r"\b(?:pip3?\s+install|pip\s+add|poetry\s+add|uv\s+add)\b([^\n]*)", re.IGNORECASE)
REPO_URL_RE = re.compile(r"(?:https?://(?:www\.)?github\.com/|git@github\.com:)([A-Za-z0-9][A-Za-z0-9-]*)/([\w.-]+)")
REPO_SHORT_RE = re.compile(
    r"^\s*(?:(?:check|scan|clone|analyze|analyse|fix)\s+)?(?:(?:the\s+|this\s+)?repo\s+)?"
    r"([A-Za-z0-9][A-Za-z0-9-]*)/([\w.-]+)\s*\??\s*$",
    re.IGNORECASE,
)


# ── Target ───────────────────────────────────────────────────────────

def detect_python_version(message):
    match = re.search(r"\b(?:python|py)\s*(3\.\d{1,2})\b", message, re.IGNORECASE)
    return match.group(1) if match else None


def detect_platform(message):
    text = message.lower()
    arm = bool(re.search(r"\b(arm|arm64|aarch64|apple silicon|m1|m2|m3|m4)\b", text))
    if re.search(r"\bwindows\b", text):
        return "win_amd64"
    if re.search(r"\b(linux|ubuntu|debian)\b", text):
        return "linux_aarch64" if arm else "linux_x86_64"
    if re.search(r"\bintel mac\b", text):
        return "darwin_x86_64"
    if re.search(r"\bapple silicon\b", text) or (arm and re.search(r"\bmac(os)?\b", text)):
        return "darwin_arm64"
    return None


def find_repo(message):
    """Returns "owner/repo" when the message points at a GitHub repository."""
    match = REPO_URL_RE.search(message) or REPO_SHORT_RE.match(message)
    if not match:
        return None
    owner, repo = match.group(1), match.group(2).rstrip(".")
    if repo.endswith(".git"):
        repo = repo[:-4]
    if repo in ("", ".", "..") or f"{owner}/{repo}".lower() in NOT_REPOS:
        return None
    return f"{owner}/{repo}"


# ── Packages named in a message ──────────────────────────────────────

def _names_after_install(text, known):
    """
    Bare names listed after `pip install` and friends. The first item is taken
    as written. A later one that isn't in the catalog only counts when the line
    is a plain command: no pinned package before it and no sentence after it.
    """
    names = []
    for match in INSTALL_RE.finditer(text):
        tokens = [t.strip("`'\"?!.:;()") for t in re.split(r"[\s,]+", match.group(1))]
        plain = PIN_MARK not in tokens and not any(t.lower() in PROSE_WORDS for t in tokens)
        skip_next, position = False, 0
        for token in tokens:
            if not token:
                continue
            if skip_next:
                skip_next = False
                continue
            if token.startswith("-"):
                skip_next = token in ("-r", "-c", "-i", "-f", "-e", "--index-url", "--extra-index-url")
                continue
            if token.lower() in SKIP_WORDS:
                continue
            if token == PIN_MARK:
                position += 1
                continue
            if token.lower() in PROSE_WORDS or not re.fullmatch(_NAME, token):
                break
            if position == 0 or plain or canonicalize_name(token) in known:
                names.append(token)
            position += 1
    return names


def _known_names(text, known):
    """Catalog packages mentioned without a version."""
    tokens = [t.strip("`'\"?!.:;()") for t in re.split(r"[\s,]+", text)]
    tokens = [t for t in tokens if t and t != PIN_MARK and t.lower() not in SKIP_WORDS]
    if not tokens:
        return []
    if all(re.fullmatch(_NAME, t) and canonicalize_name(t) in known for t in tokens):
        return tokens
    if not CHECK_INTENT_RE.search(text.lower()):
        return []
    return [
        t for t in tokens
        if re.fullmatch(_NAME, t)
        and canonicalize_name(t) in known
        and canonicalize_name(t) not in AMBIGUOUS_NAMES
    ]


def extract_requirements(message, known):
    """
    Returns [(name, specifier, had_extras)] in the order first seen. `specifier`
    is "" for a bare name.
    """
    found = {}

    def add(name, spec, extras=False):
        key = canonicalize_name(name)
        if key not in NOT_PACKAGES and key not in found:
            found[key] = (name, spec, extras)

    for match in SPEC_RE.finditer(message):
        spec = re.sub(r"\s+", "", match.group(3)).rstrip(".-")
        add(match.group(1), spec, bool(match.group(2)))

    remainder = SPEC_RE.sub(f" {PIN_MARK} ", message)
    for name in _names_after_install(remainder, known) or _known_names(remainder, known):
        add(name, "")
    return list(found.values())


# ── Turning a range or a bare name into a version ────────────────────

def _exact_version(spec):
    match = re.fullmatch(r"===?([^,*]+)", spec)
    return match.group(1) if match else None


def _supports_python(files, python_version):
    probe = f"{python_version}.99"
    for f in files:
        if f.get("yanked"):
            continue
        requires = f.get("requires_python")
        if not requires:
            return True
        try:
            if SpecifierSet(requires).contains(probe):
                return True
        except InvalidSpecifier:
            return True
    return False


def resolve_version(name, spec, python_version, fetch=_fetch_json):
    """
    Returns (version, None) or (None, reason). An exact pin is returned as is;
    otherwise the newest stable release that fits `spec` and this Python.
    """
    exact = _exact_version(spec)
    if exact:
        return exact, None

    data, error = fetch(PYPI_JSON_URL.format(package=name))
    if error == "not_found":
        return None, "not on PyPI"
    if error:
        return None, "PyPI could not be reached"

    try:
        allowed = SpecifierSet(spec)
    except InvalidSpecifier:
        return None, f"unreadable version range `{spec}`"

    fitting = []
    for text, files in data.get("releases", {}).items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if version.is_prerelease or not allowed.contains(version):
            continue
        if _supports_python(files, python_version):
            fitting.append((version, text))
    if not fitting:
        wanted = f" matching `{spec}`" if spec else ""
        return None, f"no release{wanted} supports Python {python_version}"
    return max(fitting)[1], None


def interpret(message, known, python_version, fetch=_fetch_json):
    """
    Returns {"pins": [(name, version)], "notes": [str], "only_exact": bool}.
    `only_exact` means the checker can read the original message unchanged.
    """
    requirements = extract_requirements(message, known)
    only_exact = bool(requirements) and all(
        _exact_version(spec) and not extras for _, spec, extras in requirements
    )
    if only_exact:
        return {"pins": [(n, _exact_version(s)) for n, s, _ in requirements], "notes": [], "only_exact": True}

    pins, notes = [], []
    if len(requirements) > MAX_CHAT_PACKAGES:
        notes.append(f"Only the first {MAX_CHAT_PACKAGES} of {len(requirements)} packages were checked.")
    for name, spec, extras in requirements[:MAX_CHAT_PACKAGES]:
        version, reason = resolve_version(name, spec, python_version, fetch)
        if version is None:
            notes.append(f"**{name}**: {reason}.")
            continue
        pins.append((name, version))
        if not _exact_version(spec):
            asked = f"`{name}{spec}`" if spec else f"**{name}** (no version given)"
            notes.append(f"{asked}: checking {version}, the newest release that fits Python {python_version}.")
        if extras:
            notes.append(f"**{name}** was checked without its extras.")
    return {"pins": pins, "notes": notes, "only_exact": False}


# ── Repositories ─────────────────────────────────────────────────────

def clone_repo(repo, destination):
    """Shallow clone with no credentials, no prompts and no real symlinks."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "core.symlinks=false",
         "clone", "--depth", "1", "--quiet", f"https://github.com/{repo}.git", destination],
        check=True, capture_output=True, timeout=CLONE_TIMEOUT_SECONDS, env=env,
    )


def _marker_environment(python_version, platform_key):
    system, sys_platform, os_name = {
        "win": ("Windows", "win32", "nt"),
        "dar": ("Darwin", "darwin", "posix"),
    }.get(platform_key[:3], ("Linux", "linux", "posix"))
    machine = "arm64" if platform_key == "darwin_arm64" else (
        "aarch64" if platform_key == "linux_aarch64" else ("AMD64" if system == "Windows" else "x86_64"))
    return {
        "python_version": python_version, "python_full_version": f"{python_version}.0",
        "platform_system": system, "sys_platform": sys_platform, "os_name": os_name,
        "platform_machine": machine, "extra": "",
    }


def read_requirement_lines(text, python_version, platform_key):
    """Returns ([Requirement], number of lines that could not be checked)."""
    environment = _marker_environment(python_version, platform_key)
    requirements, unreadable = [], 0
    for line in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).split(" --")[0].strip().rstrip("\\").strip()
        if not line:
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            unreadable += 1
            continue
        if requirement.url:
            unreadable += 1
        elif requirement.marker is None or requirement.marker.evaluate(environment):
            requirements.append(requirement)
    return requirements, unreadable


def check_repo(repo, python_version, platform_key, model, validate, fetch=_fetch_json, clone=clone_repo):
    """Clones `repo`, checks its requirements files and returns a chat reply."""
    lines = [f"Checked **{repo}** for Python {python_version} on {platform_key}."]
    with tempfile.TemporaryDirectory(prefix="compactiq-chat-") as workdir:
        destination = os.path.join(workdir, "repo")
        try:
            clone(repo, destination)
        except (subprocess.SubprocessError, OSError):
            return (f"I couldn't clone **{repo}**. Check the address. Only public GitHub repositories "
                    f"work here, and `git` must be installed on this machine.")

        files = find_requirements_files(destination)
        if not files:
            return (f"I cloned **{repo}** but found no `requirements*.txt` file. "
                    f"`pyproject.toml` and `setup.py` aren't read yet.")
        if len(files) > MAX_REPO_FILES:
            lines.append(f"Only the first {MAX_REPO_FILES} of {len(files)} requirements files were read.")

        budget = MAX_REPO_PACKAGES
        for path in files[:MAX_REPO_FILES]:
            name = os.path.relpath(path, destination)
            if os.path.islink(path) or os.path.getsize(path) > MAX_FILE_BYTES:
                lines.append(f"\n**{name}**: skipped (too large or a link).")
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                requirements, unreadable = read_requirement_lines(f.read(), python_version, platform_key)

            pins, asked, problems = [], {}, []
            for requirement in requirements[:budget]:
                spec = str(requirement.specifier)
                version, reason = resolve_version(requirement.name, spec, python_version, fetch)
                if version is None:
                    problems.append(f"- **{requirement.name}**: {reason}.")
                    continue
                pins.append(f"{requirement.name}=={version}")
                asked[canonicalize_name(requirement.name)] = spec or "(any version)"
            over_budget = max(len(requirements) - budget, 0)
            budget = max(budget - len(requirements), 0)

            fine = 0
            if pins:
                result = validate("pip install " + " ".join(pins), python_version=python_version,
                                  platform=platform_key, model=model, live=True, use_llm=False)
                for package in result["packages"]:
                    wanted = asked.get(canonicalize_name(package["package"]), "")
                    if package["changed"] and package["is_clean"]:
                        problems.append(
                            f"- **{package['package']}** `{wanted}`: use {package['corrected_version']} "
                            f"instead of {package['requested_version']}. {package['explanation']}")
                    elif not package["is_clean"]:
                        problems.append(
                            f"- **{package['package']}** `{wanted}`: could not confirm "
                            f"{package['requested_version']}. {package['explanation']}")
                    else:
                        fine += 1

            lines.append(f"\n**{name}**: {fine} fine, {len(problems)} to look at.")
            lines.extend(problems)
            if unreadable:
                lines.append(f"- {unreadable} line(s) not checked (`-r` includes, options or direct links).")
            if over_budget:
                lines.append(f"- {over_budget} package(s) not checked (limit of {MAX_REPO_PACKAGES} per repository).")

    lines.append("\nNothing in the repository was changed or run.")
    return "\n".join(lines)
