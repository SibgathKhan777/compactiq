"""
explain.py - Natural-language explanation and corrected-version selection.

Turns the raw signals from pycompat_model.py (ML prediction + novelty flags),
live_verify.py (PyPI ground truth) and dependency_conflicts.py (joint pin checking)
into the same contract the middleware repo's `POST /api/validate-llm-code` returns:
an explanation of what's wrong, plus a corrected version choice.

Built from templates, no LLM call required -- this matches the middleware's own
documented fallback behavior when no OPENAI_API_KEY is set ("a template-based
fallback is used"). CompactIQ never calls an LLM anywhere in this repo, by design.
"""


def explain_package_result(ml_result, live_result, conflicts_for_package):
    """
    ml_result: dict from PyCompatModel.predict() (includes is_known_package,
               is_known_platform, reliability, etc.)
    live_result: dict from live_verify.check_platform_wheel(), or None if live
                 checking was skipped/unreachable.
    conflicts_for_package: list of conflict dicts from dependency_conflicts.check_batch()
                            where depends_on == this package.
    """
    reasons = []  # real evidence against this pin: it decides is_clean
    notes = []    # what only the model doubts, shown but never acted on
    risk = 0.0

    live = live_result or {}
    exists = live.get("exists")
    has_build = exists is True and live.get("wheel_available", True)
    requires = live.get("requires_python_excludes")
    no_files = (exists is True and not live.get("wheel_available", True)
                and not live.get("sdist_available", True))

    # A missing release, or one with nothing to install, is a fact. The model's
    # opinion adds nothing to it.
    if not (exists is False or no_files):
        # Once PyPI has answered, its answer outranks an extrapolation.
        doubts = notes if exists is True else reasons
        if not ml_result["is_known_package"]:
            doubts.append(
                f"'{ml_result['package']}' was never seen during training, so the ML "
                f"prediction ({'compatible' if ml_result['is_compatible'] else 'incompatible'}, "
                f"{ml_result['confidence']:.0%} confidence) is an extrapolation, not a real signal "
                f"-- on unseen packages the model's performance is weak and highly variable "
                f"(incompatible-class recall 0.38 +/- 0.15 across 25 grouped cross-validation splits)."
            )
        if not ml_result["is_known_platform"]:
            doubts.append(
                f"platform '{ml_result['platform']}' was never seen during training "
                f"(the training set only contains darwin_x86_64) -- the ML prediction for "
                f"this platform carries no real signal."
            )

    if exists is False:
        reasons.append(
            f"{ml_result['package']}=={ml_result['version']} does not exist on PyPI "
            f"right now (checked live) -- this version was likely hallucinated, "
            f"mistyped, or has been yanked since training."
        )
        risk += 0.6
    elif requires:
        reasons.append(
            f"{ml_result['package']}=={ml_result['version']} requires Python {requires}, "
            f"and the target is {ml_result['python_version']}."
        )
        risk += 0.5
    elif no_files:
        reasons.append(
            f"Confirmed live against PyPI: {ml_result['package']}=={ml_result['version']} "
            f"publishes neither a wheel nor a source distribution for "
            f"{ml_result['platform']}/py{ml_result['python_version']} -- this is a hard fact, "
            f"not a model guess. Install will fail, full stop."
        )
        risk += 0.5
    elif exists is True and not has_build:
        reasons.append(
            f"PyPI has no prebuilt wheel for {ml_result['package']}=={ml_result['version']} "
            f"on {ml_result['platform']}/py{ml_result['python_version']} -- only a source "
            f"distribution, so install requires a working local build toolchain."
        )
        risk += 0.3
    elif live_result is not None and exists is None:
        reasons.append(
            f"could not reach PyPI to verify {ml_result['package']}=={ml_result['version']} "
            f"live (network error) -- falling back to the ML prediction alone."
        )
        risk += 0.1

    if not ml_result["is_compatible"] and ml_result["is_known_package"] and not no_files:
        # On a platform or version it never saw, the model is guessing, so a
        # build on PyPI outranks it.
        seen = ml_result["is_known_platform"] and ml_result.get("is_known_version", True)
        (notes if has_build and not seen else reasons).append(
            f"model predicts incompatible for a package it has seen before "
            f"(predicted error type: {ml_result['predicted_error_type']}, "
            f"{ml_result['confidence']:.0%} confidence)."
        )
        if seen or not has_build:
            risk += 0.4 * ml_result["confidence"]

    for c in conflicts_for_package:
        reasons.append(
            f"{c['from_package']}=={c['from_version']} declares a dependency on "
            f"{c['depends_on']}{c['required_specifier']}, but this install pins "
            f"{c['depends_on']}=={c['pinned_version']}, which violates that range."
        )
        risk += 0.5

    risk = min(round(risk, 3), 1.0)
    is_clean = len(reasons) == 0

    if is_clean:
        explanation = " ".join([
            f"{ml_result['package']}=={ml_result['version']} looks compatible: nothing on "
            f"PyPI or in this install's dependencies rules it out.", *notes,
        ])
    else:
        explanation = " ".join(reasons)

    return {"risk_score": risk, "explanation": explanation, "is_clean": is_clean, "notes": notes}


def _nearest_release(model, package, requested, python_version, platform, spec):
    """
    The working release closest to `requested`: the next release line up, at its
    latest patch, then further up, then downwards. Returns (version or None),
    or None for the whole result when PyPI could not list releases.
    """
    import live_verify
    from packaging.version import Version, InvalidVersion

    listed = live_verify.list_releases(package, platform, python_version)
    if listed is None:
        return None
    releases, published = listed

    usable = [r for r in releases if r["wheel"]]
    if not usable and requested not in published:
        # The requested version doesn't exist and nothing ships wheels, so a
        # source release is the only thing there is to offer.
        usable = [r for r in releases if r["sdist"]]

    ranked = [(Version(r["version"]), r["version"]) for r in usable if r["version"] != requested]
    if spec is not None:
        ranked = [(v, text) for v, text in ranked if spec.contains(v, prereleases=True)]
    ranked.sort(reverse=True)  # newest first; the sorts below are stable

    try:
        wanted = Version(requested)
    except (InvalidVersion, TypeError):
        wanted = None
    if wanted is not None:
        above = sorted((r for r in ranked if r[0] > wanted), key=lambda r: r[0].release[:2])
        ranked = above + [r for r in ranked if r[0] < wanted]

    for _, version in ranked:
        prediction = model.predict(package, version, python_version, platform)
        trusted = (prediction["is_known_package"] and prediction["is_known_platform"]
                   and prediction.get("is_known_version", True))
        if prediction["is_compatible"] or not trusted:
            return version
    return None


def suggest_correction(model, package, python_version, platform, live_check_fn=None, top_n=5,
                        required_specifier=None, trust_marker_exclusion=False, requested_version=None):
    """
    Recommend a replacement version. With live checking, this is the working
    release on PyPI closest to `requested_version` (see _nearest_release). Without
    it, it is the model's best-ranked version.

    required_specifier: a range that another package in the batch declares for
        this one. Candidates outside it are skipped.

    trust_marker_exclusion: pass when a real Docker install already confirmed
        the failure, which allows a platform marker even though an sdist exists.

    Returns None when no version change would help.
    """
    spec = None
    if required_specifier and required_specifier != "any":
        try:
            from packaging.specifiers import SpecifierSet
            spec = SpecifierSet(required_specifier)
        except Exception:
            spec = None

    def _satisfies(version):
        if spec is None:
            return True
        try:
            return spec.contains(version, prereleases=True)
        except Exception:
            return True

    if live_check_fn is None:
        # Nothing to verify against: the model's ranking is all there is.
        candidates = [c for c in model.recommend(package, python_version, platform, top_n=top_n)
                      if _satisfies(c["version"])]
        compatible = [c for c in candidates if c["is_compatible"]]
        return (compatible or candidates or [None])[0]

    nearest = _nearest_release(model, package, requested_version, python_version, platform, spec)
    if nearest is not None:
        return {"version": nearest, "is_compatible": True, "live_verified": True,
                "source": "nearest_release"}

    # Check whether the package is unambiguously single-platform by design
    # (e.g. pywin32 publishes only win32/win_amd64/win_arm64 wheels; pyobjc-*
    # publishes only macosx wheels) BEFORE trusting the sdist-based fallback
    # below. "An sdist exists" is NOT reliable evidence a package will
    # actually work cross-platform -- pyobjc-framework-Cocoa ships a source
    # dist alongside its macOS-only wheels, but that sdist needs macOS
    # frameworks/headers and will never successfully build on Linux or
    # Windows. Wheel-tag evidence of "every release only targets one OS" is a
    # much stronger signal than "a source archive happens to exist", so check
    # it first: if a version bump doesn't fix this, no amount of local build
    # tooling will either, and the real answer is the standard requirements.txt
    # environment-marker pattern (skip it on platforms it was never meant for),
    # not a false "sdist available, might work" fallback.
    marker_suggestion = _suggest_platform_marker_exclusion(
        package, python_version, platform, live_check_fn, trust_marker_exclusion=trust_marker_exclusion
    )
    if marker_suggestion is not None:
        return marker_suggestion

    # Some packages have a well-known `-binary` sibling on PyPI that exists
    # for exactly this situation (source-only main package needing a build
    # toolchain) -- e.g. psycopg2 -> psycopg2-binary, the standard real-world
    # fix. A genuine prebuilt wheel for the sibling package is more reliable
    # than hoping the base package's sdist happens to build, so check this
    # before falling back to that.
    binary_suggestion = _suggest_binary_variant(package, python_version, platform, live_check_fn, spec)
    if binary_suggestion is not None:
        return binary_suggestion

    return None


def _suggest_binary_variant(package, python_version, platform_key, live_check_fn, spec):
    if live_check_fn is None or package.lower().endswith("-binary"):
        return None

    import live_verify
    from packaging.version import Version, InvalidVersion

    binary_name = f"{package}-binary"
    info = live_verify.check_package_exists(binary_name)
    if not info.get("exists"):
        return None

    def _parse(v):
        try:
            return Version(v)
        except InvalidVersion:
            return None

    ranked = []
    for v in info.get("all_versions", []):
        pv = _parse(v)
        if pv is None or pv.is_prerelease or pv.is_devrelease:
            continue
        if spec is not None:
            try:
                if not spec.contains(v, prereleases=True):
                    continue
            except Exception:
                continue
        ranked.append((pv, v))
    ranked.sort(key=lambda x: x[0], reverse=True)

    for _, v in ranked[:5]:
        live = live_check_fn(binary_name, v, platform_key, python_version)
        if live.get("wheel_available"):
            return {
                "version": v,
                "is_compatible": True,
                "package_rename": binary_name,
                "source": "binary_variant_suggestion",
            }
    return None


_PLATFORM_KEY_TO_SYS_PLATFORM = {
    "darwin_x86_64": "darwin", "darwin_arm64": "darwin",
    "linux_x86_64": "linux", "linux_aarch64": "linux",
    "win_amd64": "win32",
}


def _infer_native_platform_marker(filenames):
    """
    Looking at a package's actual published wheel filenames, guess which OS
    it's exclusively built for. Returns a `sys_platform` marker value
    ("win32" / "darwin" / "linux"), or None if the package publishes for
    more than one OS family (so it's not "single-platform by design" --
    something else is actually wrong with this specific version/pin).
    """
    tags = " ".join(filenames).lower()
    has_win = any(t in tags for t in ("win32", "win_amd64", "win_arm64"))
    has_mac = "macosx" in tags
    has_linux = "manylinux" in tags or "linux_" in tags
    families = [f for f, present in (("win32", has_win), ("darwin", has_mac), ("linux", has_linux)) if present]
    return families[0] if len(families) == 1 else None


def _suggest_platform_marker_exclusion(package, python_version, platform_key, live_check_fn, trust_marker_exclusion=False):
    if live_check_fn is None:
        return None

    import live_verify

    info = live_verify.check_package_exists(package)
    if not info.get("exists"):
        return None

    latest = info["latest_version"]
    version_info = live_verify.check_version_exists(package, latest)
    files = version_info.get("files", [])

    # A published sdist is normally real evidence the maintainers intend this
    # to be buildable on other platforms (why else ship source?) -- e.g.
    # psycopg2 only publishes Windows wheels but DOES publish a source dist
    # that builds fine on Linux/Mac given a C compiler + libpq headers, which
    # is the standard "install build-essential" fix, not a platform-exclusive
    # package. But pyobjc-framework-Cocoa ALSO publishes an sdist, and that
    # one needs actual macOS frameworks that will never exist on Linux --
    # sdist presence alone can't tell these two cases apart from static
    # metadata. trust_marker_exclusion=True means a real Docker install
    # already resolved that ambiguity with an actual confirmed failure, so
    # it's safe to skip this caution and trust the wheel-tag evidence.
    has_sdist = any(f.get("packagetype") == "sdist" for f in files)
    if has_sdist and not trust_marker_exclusion:
        return None

    filenames = [f["filename"] for f in files]
    marker_platform = _infer_native_platform_marker(filenames)
    if marker_platform is None:
        return None

    this_platform_sys = _PLATFORM_KEY_TO_SYS_PLATFORM.get(platform_key)
    if marker_platform == this_platform_sys:
        return None  # it DOES support this platform -- something else is the real issue

    return {
        "version": latest,
        "is_compatible": False,
        "marker_exclude": True,
        "marker": f'sys_platform == "{marker_platform}"',
        "source": "platform_marker_suggestion",
    }
