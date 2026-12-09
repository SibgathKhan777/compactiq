"""
eval_grouped_cv.py - grouped (by package) cross-validation for CompactIQ's compatibility model.

Why this exists: eval_temporal_holdout.py scores the model on ONE package holdout (40 packages,
120 incompatible rows). One draw is noisy, so this script repeats the "unseen packages" test
many times and reports mean +/- std, then tries a few cheap ways to catch more incompatible
combinations. It uses only data.json and the existing feature code, makes no network calls, and
does not load, retrain or modify the shipped model in model/. The existing holdout evaluation
is not touched (this file only imports its helpers).

Protocol (fixed before looking at results):
  * Folds: StratifiedGroupKFold(5, shuffle) grouped by canonical package name, repeated over
    SEEDS -> 25 train/test fits per configuration. No package is ever in both train and test.
  * Metrics are for the INCOMPATIBLE class (the minority class a user needs warned about):
    recall, precision, F1; accuracy is reported next to the always-"compatible" baseline.
    Precision is undefined for a fold in which the model predicts no incompatible rows; such
    folds are excluded from the precision/F1 mean and counted.
  * Threshold tuning is NESTED: the threshold is chosen on inner grouped folds of the training
    portion only and then applied to the held-out fold. It is never tuned on the test fold.
  * Decision rule: a change is "kept" only if its paired per-fold recall beats the current
    model's on average AND in at least 2/3 of the 25 folds. Precision/F1 loss is reported either
    way.

Usage:  python eval_grouped_cv.py                 run everything (~5 min); writes eval_grouped_cv.json and
                                                  adds/refreshes the "Grouped cross-validation" section of EVAL_REPORT.md
        python eval_grouped_cv.py --render-only   re-render that section from the saved eval_grouped_cv.json
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from packaging.utils import canonicalize_name
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from eval_temporal_holdout import (build_dataset, parse_version_tuple, random_split_indices,
                                   version_holdout_indices)

warnings.filterwarnings("ignore")

DATA_PATH = "data.json"
SEEDS = [42, 43, 44, 45, 46]
N_FOLDS = 5
INNER_FOLDS = 3
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
OUT_JSON = "eval_grouped_cv.json"
EVAL_REPORT_MD = "EVAL_REPORT.md"
SECTION_START = "<!-- grouped-cv:start -->"
SECTION_END = "<!-- grouped-cv:end -->"

NEW_FEATURES = ["versions_behind_latest", "major_gap", "n_versions"]
# Existing recipe from PyCompatModel._train (compat model): RF(200, min_split 5, balanced).
RF_PARAMS = dict(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=1,
                 random_state=42, n_jobs=-1)


# ---------------------------------------------------------------------------- data / features

def load():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    df, feature_cols, mappings = build_dataset(raw)
    df["group"] = df["package"].map(canonicalize_name)
    add_identity_free_features(df)
    return df, feature_cols, mappings


def add_identity_free_features(df):
    """Label-free features computable from data.json alone (no outcomes, no timestamps).

    versions_behind_latest: how many distinct versions of the package are newer than this one
    major_gap:              latest major version in the package minus this row's major version
    n_versions:             how many distinct versions of the package were tested (maturity)
    """
    vt = df["version"].map(parse_version_tuple)
    df["_vt"] = vt
    behind, gap, nver = {}, {}, {}
    for pkg, g in df.groupby("group"):
        uniq = sorted(set(g["_vt"]))
        pos = {v: i for i, v in enumerate(uniq)}
        top_major = max(v[0] for v in uniq)
        for idx, v in zip(g.index, g["_vt"]):
            behind[idx] = len(uniq) - 1 - pos[v]
            gap[idx] = top_major - v[0]
            nver[idx] = len(uniq)
    df["versions_behind_latest"] = pd.Series(behind)
    df["major_gap"] = pd.Series(gap)
    df["n_versions"] = pd.Series(nver)
    df.drop(columns="_vt", inplace=True)


# ---------------------------------------------------------------------------- metrics

def incompat_metrics(y_true, p_incompat, thr):
    """Incompatible = class 0 of is_compatible. p_incompat = P(incompatible)."""
    pred_inc = p_incompat >= thr
    true_inc = (y_true == 0)
    tp = int(np.sum(pred_inc & true_inc))
    fp = int(np.sum(pred_inc & ~true_inc))
    fn = int(np.sum(~pred_inc & true_inc))
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (tp + fp) and (tp + fn) and (precision + recall) > 0 else (0.0 if tp + fp else float("nan")))
    acc = float(np.mean(pred_inc == true_inc))
    return {"recall": recall, "precision": precision, "f1": f1, "accuracy": acc,
            "tp": tp, "fp": fp, "fn": fn, "n_test": int(len(y_true)), "n_incompat": int(true_inc.sum())}


def _fbeta(p, r, beta):
    if not (p > 0 and r > 0) or np.isnan(p) or np.isnan(r):
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def p_incompat(model, X):
    proba = model.predict_proba(X)
    return proba[:, list(model.classes_).index(0)]


# ---------------------------------------------------------------------------- one configuration

def pick_threshold(X, y, groups, class_weight, selector, seed):
    """Choose the threshold on inner grouped folds of the TRAINING data only."""
    oof = np.zeros(len(y))
    inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    for tr, va in inner.split(X, y, groups):
        m = RandomForestClassifier(class_weight=class_weight, **RF_PARAMS).fit(X[tr], y[tr])
        oof[va] = p_incompat(m, X[va])
    best_t, best_score = 0.5, -1.0
    for t in THRESHOLDS:
        mt = incompat_metrics(y, oof, t)
        p, r = mt["precision"], mt["recall"]
        score = _fbeta(p, r, 1.0 if selector == "f1" else 2.0)
        if score > best_score + 1e-12:
            best_t, best_score = float(t), score
    return best_t


def run_config(df, name, features, class_weight="balanced", threshold="fixed", serving_faithful=False,
               mappings=None):
    """Returns the per-fold result list (len = len(SEEDS) * N_FOLDS)."""
    X_all = df[features].to_numpy(dtype=float)
    y_all = df["is_compatible"].to_numpy()
    groups = df["group"].to_numpy()
    folds = []
    for seed in SEEDS:
        outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(outer.split(X_all, y_all, groups)):
            Xtr, Xte = X_all[tr], X_all[te].copy()
            if serving_faithful:
                # What api_server does for a package that is not in data.json: package index =
                # the median index, version_recency = 0.5 (there is no version list to rank by).
                if "package_encoded" in features:
                    Xte[:, features.index("package_encoded")] = len(mappings["package_map"]) // 2
                if "version_recency" in features:
                    Xte[:, features.index("version_recency")] = 0.5
            thr = 0.5
            if threshold in ("f1", "f2"):
                thr = pick_threshold(Xtr, y_all[tr], groups[tr], class_weight, threshold, seed)
            m = RandomForestClassifier(class_weight=class_weight, **RF_PARAMS).fit(Xtr, y_all[tr])
            res = incompat_metrics(y_all[te], p_incompat(m, Xte), thr)
            res.update(seed=seed, fold=k, threshold=thr)
            folds.append(res)
    return folds


def summarize(folds):
    def stat(key):
        v = np.array([f[key] for f in folds], dtype=float)
        ok = v[~np.isnan(v)]
        return {"mean": float(ok.mean()) if len(ok) else None,
                "std": float(ok.std(ddof=1)) if len(ok) > 1 else None, "n": int(len(ok))}
    out = {k: stat(k) for k in ("recall", "precision", "f1", "accuracy")}
    out["undefined_precision_folds"] = int(sum(np.isnan(f["precision"]) for f in folds))
    out["mean_threshold"] = float(np.mean([f["threshold"] for f in folds]))
    # pooled over every fold's rows (more stable than a mean of small folds)
    tp = sum(f["tp"] for f in folds); fp = sum(f["fp"] for f in folds); fn = sum(f["fn"] for f in folds)
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    out["pooled"] = {"recall": rc, "precision": pr,
                     "f1": (2 * pr * rc / (pr + rc)) if tp + fp and tp + fn and pr + rc > 0 else float("nan")}
    return out


def paired_vs(base, cand):
    d = np.array([c["recall"] - b["recall"] for b, c in zip(base, cand)])
    return {"mean_recall_diff": float(d.mean()),
            "std_err": float(d.std(ddof=1) / np.sqrt(len(d))),
            "folds_better": int((d > 1e-12).sum()), "folds_worse": int((d < -1e-12).sum()),
            "folds_tied": int((np.abs(d) <= 1e-12).sum()), "n_folds": int(len(d))}


def decide(paired):
    keep = paired["mean_recall_diff"] > 0 and paired["folds_better"] >= (2 / 3) * paired["n_folds"]
    return bool(keep)


def side_check(df, base_feats):
    """Read-only side check: do the feature sets that win on unseen packages cost anything on
    packages the model HAS seen? Uses the same random-row and version-holdout splits (same code,
    same seed) as eval_temporal_holdout.py, so the `current` row must reproduce EVAL_REPORT.md."""
    no_id = [f for f in base_feats if f != "package_encoded"]
    sets = {"current (9 features)": base_feats,
            "+ 3 identity-free features": base_feats + NEW_FEATURES,
            "identity-free only, no new features": no_id,
            "identity-free only + 3 features": no_id + NEW_FEATURES}
    splits = {"random row split (in-distribution)": random_split_indices(df),
              "version holdout (unseen versions)": version_holdout_indices(df)}
    out = []
    y = df["is_compatible"].to_numpy()
    for sname, (tr, te) in splits.items():
        for fname, feats in sets.items():
            X = df[feats].to_numpy(dtype=float)
            m = RandomForestClassifier(class_weight="balanced", **RF_PARAMS).fit(X[tr], y[tr])
            r = incompat_metrics(y[te], p_incompat(m, X[te]), 0.5)
            out.append({"split": sname, "features": fname, "recall": r["recall"],
                        "precision": r["precision"], "f1": r["f1"], "accuracy": r["accuracy"]})
            print(f"  side check | {sname:<38} | {fname:<38} recall {r['recall']:.3f} prec {r['precision']:.3f}")
    return out


# ---------------------------------------------------------------------------- main

def main():
    if "--render-only" in sys.argv:
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            update_eval_report(json.load(f))
        print(f"refreshed the grouped-CV section of {EVAL_REPORT_MD} from {OUT_JSON}")
        return 0
    t0 = time.time()
    df, base_feats, mappings = load()
    n_inc = int((df["is_compatible"] == 0).sum())
    print(f"data.json: {len(df)} rows, {df['group'].nunique()} packages, {n_inc} incompatible "
          f"({n_inc / len(df):.1%}).  {N_FOLDS}-fold grouped CV x {len(SEEDS)} seeds = {N_FOLDS * len(SEEDS)} fits/config.\n")

    no_id = [f for f in base_feats if f != "package_encoded"]
    configs = [
        # name, features, class_weight, threshold, serving_faithful, role
        ("A. current model (9 features, balanced, thr 0.5)", base_feats, "balanced", "fixed", False, "current"),
        ("A'. current, as served for an unseen package", base_feats, "balanced", "fixed", True, "info"),
        ("B1. no class weighting", base_feats, None, "fixed", False, "change"),
        ("B2. balanced_subsample", base_feats, "balanced_subsample", "fixed", False, "change"),
        ("B3. class weight 10:1 on incompatible", base_feats, {0: 10, 1: 1}, "fixed", False, "change"),
        ("B4. class weight 30:1 on incompatible", base_feats, {0: 30, 1: 1}, "fixed", False, "change"),
        ("B5. threshold tuned (nested, max F1)", base_feats, "balanced", "f1", False, "change"),
        ("B6. threshold tuned (nested, max F2 = recall-weighted)", base_feats, "balanced", "f2", False, "change"),
        ("C1. + 3 identity-free features", base_feats + NEW_FEATURES, "balanced", "fixed", False, "change"),
        ("C2. identity-free only (no package index) + 3 features", no_id + NEW_FEATURES, "balanced", "fixed", False, "change"),
        ("C3. identity-free only, no new features", no_id, "balanced", "fixed", False, "info"),
        ("C4. + 3 features, threshold tuned (nested, F2)", base_feats + NEW_FEATURES, "balanced", "f2", False, "change"),
        ("C5. identity-free + 3 features, threshold tuned (nested, F2)", no_id + NEW_FEATURES, "balanced", "f2", False, "change"),
    ]

    results, per_fold = [], {}
    for name, feats, cw, thr, sf, role in configs:
        s = time.time()
        folds = run_config(df, name, feats, cw, thr, sf, mappings)
        per_fold[name] = folds
        results.append({"name": name, "role": role, "features": feats, "class_weight": str(cw),
                        "threshold_mode": thr, "serving_faithful": sf, "summary": summarize(folds)})
        sm = results[-1]["summary"]
        print(f"{name:<62} recall {sm['recall']['mean']:.3f}+/-{sm['recall']['std']:.3f}  "
              f"prec {sm['precision']['mean'] if sm['precision']['mean'] is not None else float('nan'):.3f}  "
              f"f1 {sm['f1']['mean'] if sm['f1']['mean'] is not None else float('nan'):.3f}  ({time.time() - s:.0f}s)")

    base_name = configs[0][0]
    base_folds = per_fold[base_name]
    for r in results:
        if r["role"] == "change":
            r["paired_vs_current"] = paired_vs(base_folds, per_fold[r["name"]])
            r["kept"] = decide(r["paired_vs_current"])

    # Which part of C2 is responsible: dropping the package index, or the 3 new features?
    c2, c3 = configs[9][0], configs[10][0]
    c2_vs_c3 = paired_vs(per_fold[c3], per_fold[c2])
    print("\nC2 (identity-free + 3 features) vs C3 (identity-free only), paired recall:", c2_vs_c3)
    print("Side check on the existing splits:")
    side = side_check(df, base_feats)

    # always-"compatible" baseline on the same folds (recall 0, precision undefined)
    base_acc = [1 - f["n_incompat"] / f["n_test"] for f in base_folds]
    baseline = {"accuracy": {"mean": float(np.mean(base_acc)), "std": float(np.std(base_acc, ddof=1))},
                "recall": 0.0, "precision": None, "f1": 0.0}

    report = {"data": {"file": DATA_PATH, "rows": int(len(df)), "packages": int(df["group"].nunique()),
                       "incompatible_rows": n_inc},
              "protocol": {"folds": N_FOLDS, "seeds": SEEDS, "fits_per_config": N_FOLDS * len(SEEDS),
                           "inner_folds_for_threshold": INNER_FOLDS, "thresholds": THRESHOLDS.tolist(),
                           "keep_rule": "paired per-fold recall: mean diff > 0 and better in >= 2/3 of folds"},
              "baseline_always_compatible": baseline, "results": results,
              "c2_vs_c3_paired_recall": c2_vs_c3, "side_check_existing_splits": side,
              "runtime_seconds": round(time.time() - t0, 1)}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    update_eval_report(report)
    print(f"\nwrote {OUT_JSON} and refreshed the grouped-CV section of {EVAL_REPORT_MD}  ({report['runtime_seconds']}s)")


def _pm(d, nd=3):
    if d["mean"] is None:
        return "n/a"
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}" if d["std"] is not None else f"{d['mean']:.{nd}f}"


def _published_split():
    """Incompatible-class numbers of the single published package holdout (eval_report.json)."""
    try:
        with open("eval_report.json", "r", encoding="utf-8") as f:
            for sp in json.load(f)["splits"]:
                if sp["split"].startswith("3."):
                    return sp["compatibility"]["incompatible_class"], sp["compatibility"]["accuracy"], sp["class_balance"]
    except (OSError, KeyError, ValueError):
        pass
    return None, None, None


def render_eval_section(rep):
    """The 'Grouped cross-validation' section of EVAL_REPORT.md. Every number is read from `rep`
    (eval_grouped_cv.json) or eval_report.json; none are typed in."""
    p, res = rep["protocol"], {r["name"][:2].rstrip(". "): r for r in rep["results"]}
    cur = res["A"]["summary"]
    b = rep["baseline_always_compatible"]
    L = ["## 7. Grouped cross-validation (unseen packages, repeated)", "",
         "The package holdout in sections 1-5 is **one** draw of 40 held-out packages. This section repeats the "
         f"\"unseen packages\" test {p['fits_per_config']} times so the number can be given with its spread. "
         f"Generated by `python eval_grouped_cv.py` from `{rep['data']['file']}` only ({rep['data']['rows']} rows, "
         f"{rep['data']['packages']} packages, {rep['data']['incompatible_rows']} incompatible); no network calls; the shipped "
         "model in `model/` is not loaded or modified.", "",
         f"**Protocol (fixed before the run).** `StratifiedGroupKFold({p['folds']}, shuffle)` grouped by canonical package name, "
         f"repeated over seeds {p['seeds']} = {p['fits_per_config']} train/test fits per configuration; no package is ever in both "
         "train and test. All metrics are for the incompatible class. `mean ± std` is the mean and sample standard deviation over "
         "those fits (they overlap across seeds, so the std describes spread between splits, not a confidence interval). "
         f"Threshold tuning is nested: the threshold is chosen on {p['inner_folds_for_threshold']} inner grouped folds of the "
         "training portion and then applied to the held-out fold. "
         f"Keep rule: {p['keep_rule']}.", ""]

    inc, acc1, bal = _published_split()
    cm, cs = cur["recall"]["mean"], cur["recall"]["std"]
    head = (f"**Result.** The current model's incompatible-class recall on unseen packages is **{cm:.2f} ± {cs:.2f}** across "
            f"{p['fits_per_config']} grouped splits (precision {_pm(cur['precision'], 2)}, F1 {_pm(cur['f1'], 2)}, accuracy "
            f"{_pm(cur['accuracy'], 3)} against {_pm(b['accuracy'], 3)} for always predicting compatible). Unseen-package "
            "performance is therefore **weak and highly variable**, not uniformly below the baseline.")
    if inc:
        z = (cm - inc["recall"]) / cs
        head += (f" The single published package split (section 1: recall {inc['recall']:.3f}, precision {inc['precision']:.3f}, "
                 f"accuracy {acc1 * 100:.1f}%) was an unlucky draw: its recall is {z:.1f} standard deviations below this mean, and "
                 f"only {bal['test_incompatible_fraction'] * 100:.1f}% of its test rows were incompatible, against "
                 f"{rep['data']['incompatible_rows'] / rep['data']['rows'] * 100:.1f}% in the whole dataset.")
    L += [head, "", "### Full results", "",
          "| Configuration | Recall | Precision | F1 | Accuracy | Mean thr. | Recall vs current (paired) | Folds better / worse | Kept? |",
          "|---|---|---|---|---|---|---|---|---|",
          f"| Always predict compatible (baseline) | 0.000 | n/a | 0.000 | {_pm(b['accuracy'])} | - | - | - | - |"]
    for r in rep["results"]:
        s_, pv = r["summary"], r.get("paired_vs_current")
        diff = f"{pv['mean_recall_diff']:+.3f} (se {pv['std_err']:.3f})" if pv else "-"
        fw = f"{pv['folds_better']} / {pv['folds_worse']} of {pv['n_folds']}" if pv else "-"
        kept = ("yes" if r["kept"] else "no") if pv else ("(current)" if r["role"] == "current" else "(info only)")
        L.append(f"| {r['name']} | {_pm(s_['recall'])} | {_pm(s_['precision'])} | {_pm(s_['f1'])} | {_pm(s_['accuracy'])} | "
                 f"{s_['mean_threshold']:.2f} | {diff} | {fw} | {kept} |")
    L += ["", "\"Kept? yes\" only means the keep rule on recall was met; it says nothing about precision or accuracy "
          "(see the reading below). A' and C3 are information-only rows, not proposed changes.", ""]

    def d(name):
        return res[name]["paired_vs_current"]
    cw = [res[k] for k in ("B1", "B2", "B3", "B4")]
    cw_lo = min(r["summary"]["recall"]["mean"] for r in cw); cw_hi = max(r["summary"]["recall"]["mean"] for r in cw)
    b5, b6, c1, c2, c3 = res["B5"], res["B6"], res["C1"], res["C2"], res["C3"]
    c2c3 = rep["c2_vs_c3_paired_recall"]
    L += ["### Reading the experiments", "",
          f"- **Class weighting did not help.** No weighting, `balanced_subsample`, and 10:1 / 30:1 weights on the incompatible class "
          f"all land at recall {cw_lo:.3f}-{cw_hi:.3f} against {cm:.3f} for the current `balanced`; none passes the keep rule "
          f"(paired differences {min(d(k)['mean_recall_diff'] for k in ('B1','B2','B3','B4')):+.3f} to "
          f"{max(d(k)['mean_recall_diff'] for k in ('B1','B2','B3','B4')):+.3f}).",
          f"- **The 3 new identity-free features did not help.** `versions_behind_latest`, `major_gap` and `n_versions` (all computed "
          f"from `data.json` without labels) give recall {c1['summary']['recall']['mean']:.3f} "
          f"({d('C1')['mean_recall_diff']:+.3f} paired, not kept). Added on top of an identity-free model they change recall by "
          f"{c2c3['mean_recall_diff']:+.3f} (se {c2c3['std_err']:.3f}; better in {c2c3['folds_better']}, worse in {c2c3['folds_worse']} "
          f"of {c2c3['n_folds']} folds), which is noise.",
          f"- **Dropping the package index helps unseen packages and hurts known ones.** C3 (no `package_encoded`, no new features) "
          f"reaches recall {c3['summary']['recall']['mean']:.3f} against {cm:.3f}; C2's apparent gain over the current model "
          "comes from this removal, not from the new features. The side check below shows what it costs on packages the model has seen.",
          f"- **Threshold tuning is the only change that moves recall materially.** Tuning for F1 (nested; mean chosen threshold "
          f"{b5['summary']['mean_threshold']:.2f}) raises recall from {cm:.3f} to {b5['summary']['recall']['mean']:.3f} "
          f"({d('B5')['mean_recall_diff']:+.3f}, better in {d('B5')['folds_better']} of {d('B5')['n_folds']} folds) at a precision cost "
          f"of {cur['precision']['mean'] - b5['summary']['precision']['mean']:.3f} "
          f"({cur['precision']['mean']:.3f} to {b5['summary']['precision']['mean']:.3f}); accuracy moves "
          f"{cur['accuracy']['mean'] * 100:.1f}% to {b5['summary']['accuracy']['mean'] * 100:.1f}%, still above the "
          f"{b['accuracy']['mean'] * 100:.1f}% baseline. This is available as an optional, off-by-default setting "
          "(`COMPACTIQ_INCOMPAT_THRESHOLD`, see README); it was only evaluated on unseen packages, **not on already-seen packages**.",
          f"- **Tuning for recall (F2) passes the keep rule but is not useful.** Recall {b6['summary']['recall']['mean']:.3f}, but "
          f"precision {b6['summary']['precision']['mean']:.3f} and accuracy {b6['summary']['accuracy']['mean'] * 100:.1f}%, well below "
          f"the {b['accuracy']['mean'] * 100:.1f}% of always answering compatible.",
          f"- **As served for an unseen package** (A': median package index and recency 0.5, which is what `_build_features` does) "
          f"recall is {res['A\'']['summary']['recall']['mean']:.3f}, higher than the evaluation-style {cm:.3f}; the holdout "
          "features in sections 1-5 are computed the evaluation way (see section 6).", "",
          "### Side check: cost on packages the model has seen", "",
          "Same random-row and version-holdout splits and code as `eval_temporal_holdout.py` (single split each, threshold 0.5); the "
          "`current` rows reproduce sections 1-2.", "",
          "| Split | Features | Incompat. recall | Precision | F1 | Accuracy |", "|---|---|---|---|---|---|"]
    for r in rep["side_check_existing_splits"]:
        L.append(f"| {r['split']} | {r['features']} | {r['recall']:.3f} | {r['precision']:.3f} | {r['f1']:.3f} | {r['accuracy']:.3f} |")
    L += ["", "Not measured: the effect of the tuned threshold on these two splits (known packages / known versions).", ""]
    return "\n".join(L)


def update_eval_report(rep, path=EVAL_REPORT_MD):
    """Insert or replace the marked grouped-CV block at the end of EVAL_REPORT.md."""
    block = f"{SECTION_START}\n{render_eval_section(rep)}\n{SECTION_END}\n"
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if SECTION_START in text:
        head = text[:text.index(SECTION_START)]
        tail = text[text.index(SECTION_END) + len(SECTION_END):].lstrip("\n")
        text = head + block + (("\n" + tail) if tail else "")
    else:
        text = text.rstrip("\n") + "\n\n" + block
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    sys.exit(main())
