"""The optional COMPACTIQ_INCOMPAT_THRESHOLD setting: OFF by default, never changes behaviour
unless explicitly set. Uses stub classifiers so every probability is exact."""
import numpy as np
import pytest

from pycompat_model import INCOMPAT_THRESHOLD_ENV, PyCompatModel, resolve_incompat_threshold


class StubCompat:
    """classes_ = [0 (incompatible), 1 (compatible)], like the real RandomForest."""
    classes_ = np.array([0, 1])

    def __init__(self, p_incompat):
        self.p = p_incompat

    def predict_proba(self, X):
        return np.array([[self.p, 1 - self.p]])

    def predict(self, X):  # scikit-learn: argmax, ties go to the first class
        return np.array([0 if self.p >= 0.5 else 1])


class StubError:
    classes_ = np.array([0, 1, 2])  # encoded: none / no_wheel / import_error

    def __init__(self, probs):
        self.probs = np.array(probs)

    def predict_proba(self, X):
        return np.array([self.probs])

    def predict(self, X):
        return np.array([self.classes_[int(np.argmax(self.probs))]])


def make_model(p_incompat, error_probs=(0.8, 0.15, 0.05)):
    m = PyCompatModel()
    m.mappings = {"package_map": {"foo": 0}, "platform_map": {"linux_x86_64": 0},
                  "error_map": {"none": 0, "no_wheel": 1, "import_error": 2},
                  "reverse_error_map": {0: "none", 1: "no_wheel", 2: "import_error"}}
    m.package_versions = {"foo": ["1.0.0"]}
    m.compat_model = StubCompat(p_incompat)
    m.error_model = StubError(error_probs)
    return m


Q = ("foo", "1.0.0", "3.12", "linux_x86_64")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(INCOMPAT_THRESHOLD_ENV, raising=False)


class TestOffByDefault:
    def test_unset_means_off(self):
        assert resolve_incompat_threshold() is None

    @pytest.mark.parametrize("raw", ["", "   "])
    def test_empty_means_off(self, monkeypatch, raw):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, raw)
        assert resolve_incompat_threshold() is None

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.36, 0.4, 0.49, 0.5, 0.7, 1.0])
    def test_unset_uses_the_classifiers_own_decision(self, p):
        r = make_model(p).predict(*Q)
        assert r["is_compatible"] == (p < 0.5)
        assert r["confidence"] == round(max(p, 1 - p), 4)
        assert "incompat_threshold" not in r

    def test_result_has_exactly_the_original_keys_when_off(self):
        assert set(make_model(0.4).predict(*Q)) == {
            "package", "version", "python_version", "platform", "is_compatible", "confidence",
            "compatibility_probability", "predicted_error_type", "is_known_package",
            "is_known_platform", "is_known_version", "reliability"}


class TestWhenSet:
    def test_flags_borderline_rows_the_default_would_pass(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        r = make_model(0.40).predict(*Q)          # default would say compatible (0.60)
        assert r["is_compatible"] is False
        assert r["incompat_threshold"] == 0.36
        assert r["confidence"] == 0.4             # probability of the class actually returned

    def test_leaves_clearly_compatible_rows_alone(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        r = make_model(0.10).predict(*Q)
        assert r["is_compatible"] is True and r["confidence"] == 0.9

    def test_boundary_is_inclusive(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        assert make_model(0.36).predict(*Q)["is_compatible"] is False
        assert make_model(0.3599).predict(*Q)["is_compatible"] is True

    def test_a_value_above_half_makes_the_model_flag_less(self, monkeypatch):
        """The setting is a plain cut-off, so a user may also raise it (precision over recall)."""
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.9")
        assert make_model(0.6).predict(*Q)["is_compatible"] is True
        assert make_model(0.95).predict(*Q)["is_compatible"] is False

    def test_a_flipped_row_never_reports_error_type_none(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        r = make_model(0.40, error_probs=(0.8, 0.05, 0.15)).predict(*Q)
        assert r["is_compatible"] is False
        assert r["predicted_error_type"] == "import_error"   # most likely non-"none" type

    def test_a_row_the_default_already_flags_keeps_its_own_error_type(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        r = make_model(0.8, error_probs=(0.1, 0.7, 0.2)).predict(*Q)
        assert r["is_compatible"] is False and r["predicted_error_type"] == "no_wheel"

    def test_recommend_and_batch_use_the_setting(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "0.36")
        m = make_model(0.40)
        assert m.predict_batch([{"package": "foo", "version": "1.0.0", "python_version": "3.12",
                                 "platform": "linux_x86_64"}])[0]["is_compatible"] is False
        assert m.recommend("foo", "3.12", "linux_x86_64")[0]["is_compatible"] is False


class TestValidation:
    @pytest.mark.parametrize("bad", ["abc", "0", "1", "-0.2", "1.5", "nan", "0.36x"])
    def test_bad_values_raise_instead_of_being_ignored(self, monkeypatch, bad):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, bad)
        with pytest.raises(ValueError, match=INCOMPAT_THRESHOLD_ENV):
            resolve_incompat_threshold()
        with pytest.raises(ValueError):
            make_model(0.4).predict(*Q)

    def test_load_fails_fast_on_a_bad_setting(self, monkeypatch):
        monkeypatch.setenv(INCOMPAT_THRESHOLD_ENV, "abc")
        with pytest.raises(ValueError):
            PyCompatModel.load("model")


def test_real_shipped_model_is_unchanged_when_off():
    """With the setting off, the shipped model gives the same answer as its own classifier."""
    m = PyCompatModel.load("model")
    for q in [("requests", "2.32.5", "3.12", "darwin_x86_64"), ("numpy", "1.19.5", "3.9", "darwin_x86_64")]:
        feats, _ = m._build_features(*q)
        r = m.predict(*q)
        assert r["is_compatible"] == bool(m.compat_model.predict(feats)[0])
        assert r["confidence"] == round(float(max(m.compat_model.predict_proba(feats)[0])), 4)
        assert "incompat_threshold" not in r
