"""json_fallback.most_incompatible: ranking, filters, and rounding that must match the PL/SQL."""
import json
import os

import pytest

import json_fallback


def row(pkg, etype, plat="darwin_x86_64", ok=False, version="1", py="3.12"):
    return {"package": pkg, "version": version, "python_version": py, "platform": plat,
            "install_success": ok or etype == "import_error", "import_success": ok,
            "error_type": "none" if ok else etype, "error_log_snippet": "", "timestamp": "2026-01-01T00:00:00"}


def rows_for(pkg, failures, total, etype="no_wheel", plat="darwin_x86_64"):
    out = [row(pkg, etype, plat, version=str(i)) for i in range(failures)]
    out += [row(pkg, "none", plat, ok=True, version=f"ok{i}") for i in range(total - failures)]
    return out


class TestRanking:
    def test_orders_by_failures_then_rate_then_name(self):
        data = (rows_for("beta", 5, 10) + rows_for("alpha", 5, 10)      # same failures + rate -> name
                + rows_for("gamma", 5, 8)                               # same failures, higher rate -> first
                + rows_for("delta", 9, 30))                             # most failures -> very first
        out = json_fallback.most_incompatible("no_wheel", rows=data)
        assert [r["package"] for r in out] == ["delta", "gamma", "alpha", "beta"]
        assert [r["rank_in_type"] for r in out] == [1, 2, 3, 4]

    def test_each_error_type_is_ranked_separately_and_sorted_by_type(self):
        data = rows_for("a", 3, 6, "no_wheel") + rows_for("b", 2, 4, "build_error")
        out = json_fallback.most_incompatible(rows=data)
        assert [(r["error_type"], r["package"], r["rank_in_type"]) for r in out] == [
            ("build_error", "b", 1), ("no_wheel", "a", 1)]

    def test_limit_applies_per_error_type(self):
        data = rows_for("a", 3, 6) + rows_for("b", 2, 6) + rows_for("c", 1, 6)
        assert [r["package"] for r in json_fallback.most_incompatible("no_wheel", limit=2, rows=data)] == ["a", "b"]

    def test_limit_is_clamped(self):
        data = [r for i in range(150) for r in rows_for(f"p{i:03d}", 1, 2)]
        assert len(json_fallback.most_incompatible(limit=1000, rows=data)) == 100
        assert len(json_fallback.most_incompatible(limit=0, rows=data)) == 1


class TestFilters:
    def test_compatible_rows_and_none_never_count_as_failures(self):
        data = [row("a", "none", ok=True)] * 3 + rows_for("b", 1, 1)
        out = json_fallback.most_incompatible(rows=data)
        assert [r["package"] for r in out] == ["b"]

    def test_total_tests_counts_every_row_of_the_package(self):
        (r,) = json_fallback.most_incompatible("no_wheel", rows=rows_for("a", 2, 8))
        assert (r["failures"], r["total_tests"], r["failure_rate"]) == (2, 8, 0.25)

    def test_platform_filter_narrows_both_failures_and_totals(self):
        data = rows_for("a", 2, 4, plat="darwin_x86_64") + rows_for("a", 1, 2, plat="linux_x86_64")
        (r,) = json_fallback.most_incompatible("no_wheel", "linux_x86_64", rows=data)
        assert (r["failures"], r["total_tests"]) == (1, 2)

    def test_error_type_filter(self):
        data = rows_for("a", 2, 4, "no_wheel") + rows_for("b", 3, 4, "build_error")
        assert {r["error_type"] for r in json_fallback.most_incompatible("build_error", rows=data)} == {"build_error"}

    def test_unknown_error_type_or_platform_gives_nothing(self):
        data = rows_for("a", 2, 4)
        assert json_fallback.most_incompatible("nope", rows=data) == []
        assert json_fallback.most_incompatible(platform_key="win_amd64", rows=data) == []

    def test_names_are_merged_by_canonical_form_and_display_name_is_the_smallest_raw_name(self):
        data = rows_for("Foo_Bar", 1, 2) + [row("foo-bar", "no_wheel", version="x")]
        (r,) = json_fallback.most_incompatible("no_wheel", rows=data)
        assert (r["package"], r["display_name"], r["failures"], r["total_tests"]) == ("foo-bar", "Foo_Bar", 2, 3)


class TestRounding:
    def test_rate_rounds_half_up_like_oracle_not_half_even_like_python(self):
        # 1/32 = 0.03125 exactly: Oracle ROUND gives 0.0313, Python round() gives 0.0312
        (r,) = json_fallback.most_incompatible("no_wheel", rows=rows_for("a", 1, 32))
        assert r["failure_rate"] == 0.0313 and round(1 / 32, 4) == 0.0312

    @pytest.mark.parametrize("f, t, expected", [(1, 3, 0.3333), (2, 3, 0.6667), (1, 1, 1.0), (7, 16, 0.4375)])
    def test_other_rates(self, f, t, expected):
        (r,) = json_fallback.most_incompatible("no_wheel", rows=rows_for("a", f, t))
        assert r["failure_rate"] == expected


class TestLoadRows:
    def test_cache_reloads_only_when_the_file_changes(self, tmp_path):
        path = tmp_path / "d.json"
        path.write_text(json.dumps([row("a", "no_wheel")]))
        first = json_fallback.load_rows(str(path))
        assert json_fallback.load_rows(str(path)) is first
        path.write_text(json.dumps([row("a", "no_wheel"), row("b", "no_wheel")]))
        os.utime(path, (os.path.getmtime(path) + 5, os.path.getmtime(path) + 5))
        assert len(json_fallback.load_rows(str(path))) == 2

    def test_the_real_data_file_answers(self):
        out = json_fallback.most_incompatible("no_wheel", limit=3)
        assert len(out) == 3 and out[0]["rank_in_type"] == 1
