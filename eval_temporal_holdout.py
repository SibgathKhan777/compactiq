"""
eval_temporal_holdout.py - Evaluate CompactIQ's real-world generalization,
as opposed to the in-distribution accuracy reported in train_model.py / pycompat_model.py.

The single random 80/20 row split used elsewhere in this repo lets the SAME package
appear in both train and test (just at a different version), so the model can partly
"memorize" a package's typical behavior instead of predicting from first principles.
That number answers "how well does this model fit packages it has already studied,"
not "how well will it perform on a version or package it hasn't seen yet" -- which is
the actual deployment scenario (predicting compatibility for package releases that
come out after the model was trained).

This script reports three splits side by side, all trained with the same
hyperparameters PyCompatModel._train() uses in production:

  1. RANDOM (baseline)   - reproduces the existing row-level 80/20 split, for reference.
  2. VERSION HOLDOUT     - per package, the newest ~20% of versions are held out as
                           test. This is the "timestamp-based" split, but built on
                           true version-release order rather than data.json's raw
                           `timestamp` field.

                           IMPORTANT: data.json's `timestamp` field is *scrape order*,
                           not release order -- every package was scraped
                           newest-version-first within an ~11 hour window on
                           2026-02-24/25 (verified below). A literal cut on that field
                           would put OLDER versions in the test set and put NEWER ones
                           in train -- backwards from what a temporal holdout is for.
                           Version number order is monotonic with real PyPI release
                           order, so it's the correct proxy for "time" here.
  3. PACKAGE HOLDOUT     - entire packages held out, never seen in any form during
                           training. This measures the cost of the "unknown package"
                           fallback in predict.py / pycompat_model.py, which silently
                           encodes an unseen package as the median index of the known
                           package list.

For every split it also reports, beyond accuracy and weighted F1: precision / recall /
F1 for the INCOMPATIBLE class, a confusion matrix, per-error-type precision / recall /
F1 for the error classifier, and two trivial baselines scored on the same test rows
(always predict "compatible"; always predict the most common error type in the
training portion). The package-holdout split additionally gets an error analysis: the
20 most confident wrong compatibility predictions.

Nothing here touches the shipped model: fresh models are trained inside this script
with the same hyperparameters as PyCompatModel._train(); model/ is never written
(only the accuracy metadata in model/config.json is read, for a consistency note).

Outputs (written next to this script):
    eval_report.json                       full machine-readable results
    EVAL_REPORT.md                         the same numbers as tables (rendered from the JSON)
    model_metrics_temporal_holdout.json    lean legacy file; app.py's retrain gate reads the
                                           PACKAGE HOLDOUT accuracy from it

Usage:
    python eval_temporal_holdout.py [data.json]
"""

import hashlib
import os
import sys
import json
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from pycompat_model import PyCompatModel

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
COMPAT_LABELS = ["incompatible", "compatible"]  # list index == the is_compatible value (0/1)
TOP_N_ERRORS = 20

# Same values PyCompatModel._train() uses; kept as constants so the report can record them.
COMPAT_PARAMS = dict(n_estimators=200, max_depth=None, min_samples_split=5,
                     min_samples_leaf=1, class_weight="balanced")
ERROR_PARAMS = dict(n_estimators=150, max_depth=8, learning_rate=0.1, min_samples_split=5)


def parse_version_tuple(version_str):
    return PyCompatModel._parse_version(version_str)


def verify_timestamp_is_scrape_order(raw_data):
    """Confirm (and print evidence) that data.json's timestamp is scrape order,
    not release order, so the reader can see why this script doesn't split on it."""
    by_pkg = defaultdict(list)
    for r in raw_data:
        by_pkg[r["package"]].append(r)

    inverted = 0
    checked = 0
    for pkg, rows in by_pkg.items():
        rows_sorted = sorted(rows, key=lambda r: r["timestamp"])
        first_v = parse_version_tuple(rows_sorted[0]["version"])
        last_v = parse_version_tuple(rows_sorted[-1]["version"])
        checked += 1
        if first_v > last_v:
            inverted += 1

    print(f"Timestamp-order check: {inverted}/{checked} packages were scraped "
          f"newest-version-first (i.e. raw timestamp order is INVERTED relative to "
          f"release order).")
    print("-> Using version-release order as the time axis instead of raw timestamp.\n")


def build_dataset(raw_data):
    model = PyCompatModel()
    df = pd.DataFrame(raw_data)
    df = model._engineer_features(df)
    feature_cols = model._feature_columns()
    return df, feature_cols, model.mappings


def _r(x, nd=4):
    """Round for output; None (metric undefined) stays None rather than becoming 0."""
    return None if x is None else round(float(x), nd)


def _confusion(y_true, y_pred, n_classes):
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def _class_counts(cm, i):
    tp = int(cm[i, i])
    fp = int(cm[:, i].sum()) - tp
    fn = int(cm[i, :].sum()) - tp
    return tp, fp, fn


def _prf(tp, fp, fn):
    """
    Precision / recall / F1 for one class from raw counts. A metric whose
    denominator is zero is reported as None (undefined), NOT 0 -- "the model
    never predicted this class" is a different statement from "it was always
    wrong when it did". F1 for a class with no true rows is None as well.
    """
    predicted, support = tp + fp, tp + fn
    precision = tp / predicted if predicted else None
    recall = tp / support if support else None
    f1 = 2 * tp / (2 * tp + fp + fn) if support else None
    return {"precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "support": int(support), "predicted": int(predicted)}


def compat_metrics(y_true, y_pred):
    """Binary compatibility task; the class of interest is INCOMPATIBLE (index 0)."""
    cm = _confusion(y_true, y_pred, 2)
    tp, fp, fn = _class_counts(cm, 0)
    return {
        "accuracy": _r(np.trace(cm) / cm.sum()),
        "incompatible_class": _prf(tp, fp, fn),
        "confusion_matrix": {"labels": COMPAT_LABELS, "rows": "true", "cols": "predicted",
                             "matrix": cm.tolist()},
    }


def error_type_metrics(y_true, y_pred, class_names):
    """
    Per-error-type precision/recall/F1 plus macro F1. Macro F1 averages only
    over classes that actually occur in the test rows (support > 0); a class
    with no true rows has no recall, so it can't meaningfully count.
    """
    cm = _confusion(y_true, y_pred, len(class_names))
    per_class, f1s = {}, []
    for i, name in enumerate(class_names):
        tp, fp, fn = _class_counts(cm, i)
        per_class[name] = _prf(tp, fp, fn)
        if tp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {
        "macro_f1": _r(np.mean(f1s)) if f1s else None,
        "per_class": per_class,
        "confusion_matrix": {"labels": list(class_names), "rows": "true", "cols": "predicted",
                             "matrix": cm.tolist()},
    }


def top_confident_errors(df, test_idx, yc_test, yc_pred, confidence, ye_pred, class_names,
                         n=TOP_N_ERRORS):
    """
    The n wrong compatibility predictions the model was MOST sure about
    (confidence = max class probability), with the row's identity and labels.
    Sorted by confidence descending; ties broken by package/version/python so
    the list is deterministic. Also reports how many further wrong predictions
    sit at exactly the cutoff confidence, so a tie at rank n isn't hidden.
    """
    test_rows = df.iloc[test_idx].reset_index(drop=True)
    wrong = np.flatnonzero(yc_pred != yc_test)
    ranked = sorted(
        wrong,
        key=lambda i: (-float(confidence[i]), test_rows.at[i, "package"],
                       str(test_rows.at[i, "version"]), str(test_rows.at[i, "python_version"])),
    )
    top = ranked[:n]
    ties_beyond = 0
    if len(ranked) > n and top:
        cutoff = float(confidence[top[-1]])
        ties_beyond = sum(1 for i in ranked[n:] if float(confidence[i]) == cutoff)
    rows = []
    for i in top:
        r = test_rows.loc[i]
        rows.append({
            "package": r["package"], "version": str(r["version"]),
            "python_version": str(r["python_version"]), "platform": r["platform"],
            "true_label": COMPAT_LABELS[int(yc_test[i])],
            "predicted_label": COMPAT_LABELS[int(yc_pred[i])],
            "confidence": _r(confidence[i]),
            "true_error_type": r["error_type"],
            "predicted_error_type": class_names[int(ye_pred[i])],
        })
    return {
        "ranked_by": "compatibility classifier's max class probability, descending",
        "n_wrong": int(len(wrong)), "n_test": int(len(yc_test)),
        "ties_at_cutoff_not_shown": int(ties_beyond),
        "rows": rows,
    }


def train_and_eval(df, feature_cols, train_idx, test_idx, label,
                   class_names=None, detailed=False, error_analysis=False, verbose=True):
    _print = print if verbose else (lambda *a, **k: None)

    X = df[feature_cols].values
    y_compat = df["is_compatible"].values
    y_error = df["error_type_encoded"].values

    X_train, X_test = X[train_idx], X[test_idx]
    yc_train, yc_test = y_compat[train_idx], y_compat[test_idx]
    ye_train, ye_test = y_error[train_idx], y_error[test_idx]

    compat_model = RandomForestClassifier(
        **COMPAT_PARAMS, random_state=RANDOM_STATE, n_jobs=-1,
    )
    compat_model.fit(X_train, yc_train)
    yc_proba = compat_model.predict_proba(X_test)
    yc_pred = compat_model.classes_[yc_proba.argmax(axis=1)]
    compat_acc = accuracy_score(yc_test, yc_pred)
    compat_f1 = f1_score(yc_test, yc_pred, average="weighted", zero_division=0)

    error_model = GradientBoostingClassifier(**ERROR_PARAMS, random_state=RANDOM_STATE)
    error_model.fit(X_train, ye_train)
    ye_pred = error_model.predict(X_test)
    error_acc = accuracy_score(ye_test, ye_pred)
    error_f1 = f1_score(ye_test, ye_pred, average="weighted", zero_division=0)

    _print("=" * 70)
    _print(f"{label}  (train={len(train_idx)}, test={len(test_idx)})")
    _print("=" * 70)
    _print(f"Compatibility -> accuracy: {compat_acc:.4f}  f1: {compat_f1:.4f}")
    _print(f"Error type    -> accuracy: {error_acc:.4f}  f1: {error_f1:.4f}")
    if verbose:
        print(classification_report(yc_test, yc_pred, target_names=COMPAT_LABELS, zero_division=0))
        print()

    result = {
        "split": label,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "compatibility": {"accuracy": _r(compat_acc), "f1_score": _r(compat_f1)},
        "error_type": {"accuracy": _r(error_acc), "f1_score": _r(error_f1)},
    }
    if not detailed:
        return result

    n_err = len(class_names)
    cm = compat_metrics(yc_test, yc_pred)
    result["compatibility"]["incompatible_class"] = cm["incompatible_class"]
    result["compatibility"]["confusion_matrix"] = cm["confusion_matrix"]
    em = error_type_metrics(ye_test, ye_pred, class_names)
    result["error_type"].update(em)

    n_incompat = int((yc_test == 0).sum())
    result["class_balance"] = {
        "test_incompatible": n_incompat,
        "test_compatible": int(len(yc_test) - n_incompat),
        "test_incompatible_fraction": _r(n_incompat / len(yc_test)),
    }

    # Baselines scored on the exact same test rows.
    base_compat = compat_metrics(yc_test, np.ones_like(yc_test))
    majority = int(np.bincount(ye_train, minlength=n_err).argmax())
    base_err_pred = np.full_like(ye_test, majority)
    base_err = error_type_metrics(ye_test, base_err_pred, class_names)
    result["baselines"] = {
        "always_compatible": base_compat,
        "majority_error_type": {
            "predicts": class_names[majority],
            "accuracy": _r(accuracy_score(ye_test, base_err_pred)),
            "f1_score": _r(f1_score(ye_test, base_err_pred, average="weighted", zero_division=0)),
            "macro_f1": base_err["macro_f1"],
            "per_class": base_err["per_class"],
        },
    }

    if error_analysis:
        result["error_analysis"] = top_confident_errors(
            df, test_idx, yc_test, yc_pred, yc_proba.max(axis=1), ye_pred, class_names)

    if verbose:
        ic = cm["incompatible_class"]
        print(f"Incompatible class -> precision: {ic['precision']}  recall: {ic['recall']}  "
              f"f1: {ic['f1']}  (support {ic['support']} of {len(yc_test)} test rows)")
        m = cm["confusion_matrix"]["matrix"]
        print("Confusion matrix (rows = true, cols = predicted):")
        print(f"{'':<16}{'pred incompat':>15}{'pred compat':>13}")
        print(f"{'true incompat':<16}{m[0][0]:>15}{m[0][1]:>13}")
        print(f"{'true compat':<16}{m[1][0]:>15}{m[1][1]:>13}")
        print(f"Error type macro F1: {em['macro_f1']}")
        print(f"{'  error type':<16}{'precision':>11}{'recall':>9}{'f1':>8}{'support':>9}{'predicted':>11}")
        for name, c in em["per_class"].items():
            print(f"  {name:<14}{_fmt(c['precision']):>11}{_fmt(c['recall']):>9}{_fmt(c['f1']):>8}"
                  f"{c['support']:>9}{c['predicted']:>11}")
        print()
    return result


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def random_split_indices(df):
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=RANDOM_STATE, stratify=df["is_compatible"].values
    )
    return train_idx, test_idx


def version_holdout_indices(df, holdout_frac=0.2):
    """Per package, hold out the newest ~holdout_frac of *distinct versions* (not rows)."""
    train_idx, test_idx = [], []
    for pkg, group in df.groupby("package"):
        versions = sorted(
            group["version"].unique(),
            key=lambda v: parse_version_tuple(v),
        )
        n_holdout = max(1, math.ceil(len(versions) * holdout_frac))
        holdout_versions = set(versions[-n_holdout:])
        mask_test = group["version"].isin(holdout_versions)
        test_idx.extend(group.index[mask_test].tolist())
        train_idx.extend(group.index[~mask_test].tolist())
    return np.array(train_idx), np.array(test_idx)


def package_holdout_indices(df, holdout_frac=0.2):
    """Hold out entire packages -- never seen in training in any version/row."""
    packages = sorted(df["package"].unique())
    rng = np.random.RandomState(RANDOM_STATE)
    rng.shuffle(packages)
    n_holdout = max(1, math.ceil(len(packages) * holdout_frac))
    holdout_packages = set(packages[:n_holdout])
    mask_test = df["package"].isin(holdout_packages)
    test_idx = df.index[mask_test].to_numpy()
    train_idx = df.index[~mask_test].to_numpy()
    return train_idx, test_idx, sorted(holdout_packages)


def package_holdout_split_label():
    """The exact `split` string package_holdout_indices' result is filed under
    in run_all_splits()'s output -- callers that need to pick that split back
    out of a saved model_metrics_temporal_holdout.json (e.g. app.py's regression
    gate) should match on this substring rather than assuming list position."""
    return "PACKAGE HOLDOUT"


def run_all_splits(data_path="data.json", verbose=True, detailed=False):
    """
    Runs all three splits and returns the `results` list without touching disk.
    Importable by other modules (e.g. app.py's retrain gate) that need a fresh
    package-holdout number without shelling out to this script.

    detailed=False (default) returns the lean legacy shape (accuracy + weighted
    F1 per task) that app.py's gate reads. detailed=True adds, per split: the
    incompatible-class precision/recall/F1, confusion matrices, per-error-type
    metrics, the two baselines, and -- for the package holdout -- the error
    analysis. Existing keys and values are identical in both modes.
    """
    _print = print if verbose else (lambda *a, **k: None)

    with open(data_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    if verbose:
        verify_timestamp_is_scrape_order(raw_data)

    df, feature_cols, mappings = build_dataset(raw_data)
    class_names = [mappings["reverse_error_map"][i] for i in range(len(mappings["error_map"]))]
    kw = dict(class_names=class_names, detailed=detailed, verbose=verbose)
    _print(f"Loaded {len(df)} rows, {df['package'].nunique()} packages\n")

    results = []

    train_idx, test_idx = random_split_indices(df)
    results.append(train_and_eval(df, feature_cols, train_idx, test_idx,
                                   "1. RANDOM ROW SPLIT (existing baseline, in-distribution)", **kw))

    train_idx, test_idx = version_holdout_indices(df)
    results.append(train_and_eval(df, feature_cols, train_idx, test_idx,
                                   "2. VERSION HOLDOUT (newest ~20% of versions per package)", **kw))

    train_idx, test_idx, held_out_pkgs = package_holdout_indices(df)
    r = train_and_eval(df, feature_cols, train_idx, test_idx,
                        f"3. {package_holdout_split_label()} (entire packages never seen in training)",
                        error_analysis=detailed, **kw)
    r["held_out_packages_sample"] = held_out_pkgs[:10]
    if detailed:
        r["held_out_packages"] = held_out_pkgs
    results.append(r)

    return results


def _legacy_view(result):
    """The lean per-split shape model_metrics_temporal_holdout.json has always had."""
    out = {
        "split": result["split"],
        "train_size": result["train_size"],
        "test_size": result["test_size"],
        "compatibility": {k: result["compatibility"][k] for k in ("accuracy", "f1_score")},
        "error_type": {k: result["error_type"][k] for k in ("accuracy", "f1_score")},
    }
    if "held_out_packages_sample" in result:
        out["held_out_packages_sample"] = result["held_out_packages_sample"]
    return out


def _shipped_model_metrics():
    """Read-only: the accuracy numbers stored in model/config.json, for a consistency note."""
    path = os.path.join(HERE, "model", "config.json")
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)["metadata"]["metrics"]
        return {"compat_accuracy": m["compatibility"]["accuracy"],
                "error_type_accuracy": m["error_type"]["accuracy"]}
    except (OSError, KeyError, ValueError):
        return None


def build_report(results, data_path):
    with open(data_path, "rb") as f:
        raw = f.read()
    rows = json.loads(raw.decode("utf-8"))
    is_compat = [bool(r["install_success"] and r["import_success"]) for r in rows]
    shipped = _shipped_model_metrics()
    random_split = results[0]
    return {
        "dataset": {
            "file": os.path.basename(data_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "rows": len(rows),
            "packages": len({r["package"] for r in rows}),
            "compatible": sum(is_compat),
            "incompatible": len(rows) - sum(is_compat),
            "error_type_counts": dict(Counter(r["error_type"] for r in rows).most_common()),
            "platform_counts": dict(Counter(r["platform"] for r in rows).most_common()),
            "none_exactly_equals_compatible": all((r["error_type"] == "none") == c
                                                   for r, c in zip(rows, is_compat)),
        },
        "method": {
            "random_state": RANDOM_STATE,
            "holdout_fraction": 0.2,
            "compatibility_model": {"type": "RandomForestClassifier", **COMPAT_PARAMS},
            "error_type_model": {"type": "GradientBoostingClassifier", **ERROR_PARAMS},
            "baselines": {
                "always_compatible": "predicts 'compatible' for every test row",
                "majority_error_type": "predicts the most common error type in that split's training rows for every test row",
            },
            "shipped_model_check": {
                "shipped_model_config_json": shipped,
                "random_split_here": {
                    "compat_accuracy": random_split["compatibility"]["accuracy"],
                    "error_type_accuracy": random_split["error_type"]["accuracy"],
                },
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "splits": results,
    }


# --------------------------------------------------------------------------
# Markdown rendering (everything below reads the report dict -- no numbers are typed in)
# --------------------------------------------------------------------------

SPLIT_SHORT = [
    ("Random row split", "in-distribution (packages seen in training)"),
    ("Version holdout", "newest ~20% of each package's versions held out"),
    ("Package holdout", "unseen packages"),
]


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render_markdown(report):
    ds, env, splits = report["dataset"], report["environment"], report["splits"]
    L = []
    add = L.append

    add("# CompactIQ evaluation report")
    add("")
    add("Generated by `python eval_temporal_holdout.py` and rendered from `eval_report.json`; "
        "every number here is read from that file. "
        f"Data: `{ds['file']}` ({ds['rows']} rows, {ds['packages']} packages, "
        f"{ds['compatible']} compatible / {ds['incompatible']} incompatible, sha256 `{ds['sha256'][:12]}`). "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}.")
    add("")
    add("The models scored here are fresh ones trained inside the script with the same "
        "hyperparameters as `PyCompatModel._train()`; the shipped model in `model/` is not loaded or modified. "
        "\"Incompatible\" is the class of interest throughout, because it is the minority class and the one a "
        "user actually needs warned about.")
    add("")

    # ---- headline
    add("## 1. Headline: in-distribution vs unseen")
    add("")
    rows = []
    for (name, what), r in zip(SPLIT_SHORT, splits):
        ic, cb = r["compatibility"]["incompatible_class"], r["class_balance"]
        rows.append([f"**{name}**", what, f"{r['test_size']} ({cb['test_incompatible']})",
                     _pct(r["compatibility"]["accuracy"]), _fmt(ic["precision"]), _fmt(ic["recall"]),
                     _fmt(ic["f1"]), _pct(r["error_type"]["accuracy"]), _fmt(r["error_type"]["macro_f1"])])
    L += _table(["Split", "What it tests", "Test rows (incompatible)", "Compat. accuracy",
                 "Incompat. precision", "Incompat. recall", "Incompat. F1",
                 "Error-type accuracy", "Error-type macro F1"], rows)
    add("")
    add("`n/a` means undefined (the model never predicted that class, so there is no precision to compute).")
    add("")

    # ---- baselines
    add("## 2. Model vs baselines (same test rows)")
    add("")
    add("### Compatibility (compatible vs incompatible)")
    add("")
    rows = []
    for (name, _), r in zip(SPLIT_SHORT, splits):
        m, b = r["compatibility"], r["baselines"]["always_compatible"]
        for who, d, delta in (("Model", m, (m["accuracy"] - b["accuracy"]) * 100),
                              ("Always predict compatible", b, None)):
            ic = d["incompatible_class"]
            rows.append([name if who == "Model" else "", who, _pct(d["accuracy"]),
                         "" if delta is None else f"{delta:+.1f} pp",
                         _fmt(ic["precision"]), _fmt(ic["recall"]), _fmt(ic["f1"])])
    L += _table(["Split", "Predictor", "Accuracy", "Model minus baseline",
                 "Incompat. precision", "Incompat. recall", "Incompat. F1"], rows)
    add("")
    add("### Error type")
    add("")
    rows = []
    for (name, _), r in zip(SPLIT_SHORT, splits):
        m, b = r["error_type"], r["baselines"]["majority_error_type"]
        for who, d, delta in (("Model", m, (m["accuracy"] - b["accuracy"]) * 100),
                              (f"Always predict `{b['predicts']}`", b, None)):
            rows.append([name if who == "Model" else "", who, _pct(d["accuracy"]),
                         "" if delta is None else f"{delta:+.1f} pp",
                         _fmt(d["f1_score"]), _fmt(d["macro_f1"])])
    L += _table(["Split", "Predictor", "Accuracy", "Model minus baseline", "Weighted F1", "Macro F1"], rows)
    add("")

    # ---- confusion matrices
    add("## 3. Compatibility confusion matrices")
    add("")
    for (name, _), r in zip(SPLIT_SHORT, splits):
        mat = r["compatibility"]["confusion_matrix"]["matrix"]
        add(f"**{name}** (rows = true, columns = predicted)")
        add("")
        L += _table(["", "predicted incompatible", "predicted compatible"],
                    [["**true incompatible**", mat[0][0], mat[0][1]],
                     ["**true compatible**", mat[1][0], mat[1][1]]])
        add("")

    # ---- per error type
    add("## 4. Error classifier, per error type")
    add("")
    add("`support` is the number of true test rows of that type, `predicted` how many rows the model assigned to it. "
        "The full 6x6 confusion matrices are in `eval_report.json`.")
    add("")
    for (name, _), r in zip(SPLIT_SHORT, splits):
        add(f"**{name}**")
        add("")
        rows = [[f"`{c}`", v["support"], v["predicted"], _fmt(v["precision"]), _fmt(v["recall"]), _fmt(v["f1"])]
                for c, v in r["error_type"]["per_class"].items()]
        L += _table(["Error type", "support", "predicted", "Precision", "Recall", "F1"], rows)
        add("")

    # ---- error analysis
    pkg = splits[2]
    ea = pkg["error_analysis"]
    add("## 5. Error analysis: package holdout")
    add("")
    add(f"{ea['n_wrong']} of {ea['n_test']} held-out rows are predicted wrongly by the compatibility classifier. "
        f"The {len(ea['rows'])} it was most confident about ({ea['ranked_by']}):")
    add("")
    rows = [[i, f"`{e['package']}`", f"`{e['version']}`", e["python_version"], e["true_label"],
             e["predicted_label"], _fmt(e["confidence"], 4), f"`{e['true_error_type']}`",
             f"`{e['predicted_error_type']}`"]
            for i, e in enumerate(ea["rows"], 1)]
    L += _table(["#", "Package", "Version", "Python", "True", "Predicted", "Confidence",
                 "True error type", "Error model's guess"], rows)
    add("")
    if ea["ties_at_cutoff_not_shown"]:
        add(f"{ea['ties_at_cutoff_not_shown']} further wrong predictions have exactly the same confidence as #{len(ea['rows'])}; "
            "ties are broken alphabetically by package/version/Python, so which of them make the cut is arbitrary.")
        add("")

    # ---- caveats
    held = pkg["held_out_packages"]
    ec = ds["error_type_counts"]
    add("## 6. Method and caveats")
    add("")
    add(f"- **One fixed-seed split per row of the headline table** (seed {report['method']['random_state']}). "
        f"The package holdout holds out {len(held)} of {ds['packages']} packages "
        f"({pkg['test_size']} test rows, {pkg['class_balance']['test_incompatible']} incompatible). A different seed or "
        "a different set of held-out packages would give different numbers, most of all for the incompatible class "
        f"and for rare error types (`build_error`: {ec.get('build_error', 0)} rows in the whole dataset, "
        f"`timeout`: {ec.get('timeout', 0)}).")
    add("- **The holdout features are not computed exactly the way production computes them.** `package_encoded` "
        "(an integer id per package) and `version_recency` (rank within the package's version list) are computed over "
        "the full dataset before splitting, so held-out rows carry real ids and real recency values. In production, "
        "`PyCompatModel._build_features` encodes an unseen package as the median package index and an unseen "
        "version's recency as 0.5. The package-holdout numbers approximate the unseen-package case; they do not "
        "replicate it exactly.")
    plats = ", ".join(f"`{k}` {v}" for k, v in ds["platform_counts"].items())
    add(f"- **Platform coverage is narrow** ({plats} rows), so none of these numbers say anything about how the "
        "model does on other platforms.")
    if ds["none_exactly_equals_compatible"]:
        add("- In this dataset `error_type == \"none\"` holds for exactly the compatible rows, so the error "
            "classifier's accuracy is dominated by that one class; read the macro F1 and the per-error-type tables, "
            "not just accuracy.")
    add("- The error classifier is trained on all rows (including `none`), as in production.")
    chk = report["method"]["shipped_model_check"]
    if chk["shipped_model_config_json"]:
        s_, h_ = chk["shipped_model_config_json"], chk["random_split_here"]
        add(f"- **Consistency with the shipped model:** `model/config.json` records compatibility accuracy "
            f"{_pct(s_['compat_accuracy'])} and error-type accuracy {_pct(s_['error_type_accuracy'])}; the random row split "
            f"here gives {_pct(h_['compat_accuracy'])} and {_pct(h_['error_type_accuracy'])}. Those stored figures are "
            "the in-distribution numbers, which is why the random row split is labelled in-distribution above.")
    return "\n".join(L) + "\n"


def print_summary(results):
    """Console comparison of model vs baselines, then the package-holdout error analysis."""
    print("=" * 100)
    print("MODEL vs BASELINES (same test rows; 'n/a' = undefined)")
    print("=" * 100)
    hdr = f"{'split':<18}{'predictor':<28}{'accuracy':>9}{'inc.P':>8}{'inc.R':>8}{'inc.F1':>8}"
    print("Compatibility (class of interest: incompatible)")
    print(hdr)
    for (name, _), r in zip(SPLIT_SHORT, results):
        for who, d in (("Model", r["compatibility"]), ("Always compatible", r["baselines"]["always_compatible"])):
            ic = d["incompatible_class"]
            print(f"{name if who == 'Model' else '':<18}{who:<28}{d['accuracy']:>9.4f}"
                  f"{_fmt(ic['precision']):>8}{_fmt(ic['recall']):>8}{_fmt(ic['f1']):>8}")
    print()
    print("Error type")
    print(f"{'split':<18}{'predictor':<28}{'accuracy':>9}{'wtd F1':>8}{'macro F1':>10}")
    for (name, _), r in zip(SPLIT_SHORT, results):
        b = r["baselines"]["majority_error_type"]
        for who, d in (("Model", r["error_type"]), (f"Always '{b['predicts']}'", b)):
            print(f"{name if who == 'Model' else '':<18}{who:<28}{d['accuracy']:>9.4f}"
                  f"{_fmt(d['f1_score']):>8}{_fmt(d['macro_f1']):>10}")
    print()
    ea = results[2]["error_analysis"]
    print("=" * 100)
    print(f"ERROR ANALYSIS, PACKAGE HOLDOUT: {ea['n_wrong']} of {ea['n_test']} wrong; "
          f"{len(ea['rows'])} most confident wrong compatibility predictions")
    print("=" * 100)
    print(f"{'#':>2} {'package':<28}{'version':<14}{'py':<6}{'true':<14}{'predicted':<14}{'conf':>7}  "
          f"{'true err':<13}{'err model'}")
    for i, e in enumerate(ea["rows"], 1):
        print(f"{i:>2} {e['package']:<28}{e['version']:<14}{e['python_version']:<6}{e['true_label']:<14}"
              f"{e['predicted_label']:<14}{e['confidence']:>7.4f}  {e['true_error_type']:<13}{e['predicted_error_type']}")
    if ea["ties_at_cutoff_not_shown"]:
        print(f"({ea['ties_at_cutoff_not_shown']} more wrong predictions tie with #{len(ea['rows'])} on confidence)")
    print()


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data.json")
    results = run_all_splits(data_path, detailed=True)
    report = build_report(results, data_path)

    _write(os.path.join(HERE, "model_metrics_temporal_holdout.json"),
           json.dumps({"splits": [_legacy_view(r) for r in results]}, indent=2))
    _write(os.path.join(HERE, "eval_report.json"), json.dumps(report, indent=2) + "\n")
    md_path = os.path.join(HERE, "EVAL_REPORT.md")
    md = render_markdown(report)
    # eval_grouped_cv.py appends a marked section to this file; keep it when the report is regenerated.
    try:
        with open(md_path, "r", encoding="utf-8") as f:
            old_md = f.read()
        a, b = old_md.index("<!-- grouped-cv:start -->"), old_md.index("<!-- grouped-cv:end -->")
        md = md.rstrip("\n") + "\n\n" + old_md[a:b + len("<!-- grouped-cv:end -->")] + "\n"
    except (OSError, ValueError):
        pass
    _write(md_path, md)

    print_summary(results)
    print("Saved eval_report.json, EVAL_REPORT.md and model_metrics_temporal_holdout.json")


if __name__ == "__main__":
    main()
