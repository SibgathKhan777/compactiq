---
language: en
license: mit
library_name: scikit-learn
tags:
  - python
  - package-compatibility
  - prediction
  - scikit-learn
  - tabular-classification
metrics:
  - accuracy
  - precision
  - recall
model-index:
  - name: pycompat-predictor
    results:
      - task:
          type: tabular-classification
          name: Package Compatibility Prediction
        dataset:
          name: data.json (5504 rows), unseen-package holdout
          type: custom
        metrics:
          - name: Accuracy (unseen packages)
            type: accuracy
            value: 0.8774
          - name: Incompatible-class recall (unseen packages)
            type: recall
            value: 0.0917
          - name: Incompatible-class precision (unseen packages)
            type: precision
            value: 0.275
      - task:
          type: tabular-classification
          name: Package Compatibility Prediction
        dataset:
          name: data.json (5504 rows), unseen-version holdout
          type: custom
        metrics:
          - name: Accuracy (unseen versions)
            type: accuracy
            value: 0.9659
          - name: Incompatible-class recall (unseen versions)
            type: recall
            value: 0.8558
---

# PyCompat — Python Package Compatibility Predictor

AI model that predicts whether a Python package version is compatible with a given system
(OS, Python version, platform) and recommends the best compatible versions.

## Model Details

- **Model Type:** Random Forest (compatibility) + Gradient Boosting (error type)
- **Training Data:** 5504 compatibility test records
- **Packages:** 198 unique packages
- **Python Versions:** 3.10, 3.11, 3.12, 3.9
- **Platforms:** darwin_x86_64, linux_x86_64

## Performance

Accuracy depends heavily on how the test set is chosen, so these are the numbers for three
different splits of the same 5504 rows (full detail in [`EVAL_REPORT.md`](../EVAL_REPORT.md),
produced by `python eval_temporal_holdout.py`). "Incompatible" is the minority class (18.6% of
rows) and the one a user needs warned about, so its precision and recall are shown next to
accuracy. The baseline is a predictor that always says "compatible".

| Split | What it tests | Test rows | Compat. accuracy | Always-compatible baseline | Incompatible precision | Incompatible recall |
|-------|---------------|-----------|------------------|----------------------------|------------------------|---------------------|
| In-distribution (random row split) | packages seen in training | 1101 | 97.1% | 81.4% | 0.994 | 0.849 |
| Unseen versions (newest ~20% held out) | new releases of known packages | 1584 | 96.6% | 80.3% | 0.967 | 0.856 |
| **Unseen packages** | packages never seen in training | 1126 | **87.7%** | 89.3% | 0.275 | 0.092 |

What this means:

- On packages and versions it has seen, the model catches about 85% of incompatible
  combinations and is almost always right when it flags one.
- **On entirely unseen packages it does not generalise.** Accuracy there (87.7%) is below the
  always-compatible baseline (89.3%), and it catches only about 9% of incompatible
  combinations. For a package the model has not seen, treat its answer as weak evidence and
  verify with live checks (PyPI metadata, Docker install).
- The previous headline of 97.1% is the in-distribution row. It is reproduced here (97.1%),
  but it is not a measure of how the model behaves on new packages.

Error-type classifier (Gradient Boosting) accuracy: 97.9% in-distribution, 95.8% on unseen
versions, 86.2% on unseen packages (always-predict-`none` baselines: 81.4%, 80.3%, 89.3%).

## Usage

```python
from pycompat_model import PyCompatModel

# Load model
model = PyCompatModel.load("./model")

# Single prediction
result = model.predict("boto3", "1.42.49", "3.12", "darwin_x86_64")
print(result)
# {'is_compatible': True, 'confidence': 0.9977, 'predicted_error_type': 'none', ...}

# Get recommendations
recs = model.recommend("alembic", "3.9")
for r in recs:
    status = "✅" if r["is_compatible"] else "❌"
    print(f"  v{r['version']} {status} ({r['confidence']:.0%})")

# Batch prediction
results = model.predict_batch([
    {"package": "boto3", "version": "1.42.49", "python_version": "3.12"},
    {"package": "alembic", "version": "1.18.4", "python_version": "3.9"},
])
```

## Error Types Predicted

| Error Type | Description |
|-----------|-------------|
| `none` | Fully compatible |
| `no_wheel` | No compatible wheel/distribution found |
| `import_error` | Installs but fails to import |
| `abi_mismatch` | ABI incompatibility with dependencies |
| `build_error` | Failed to build from source |
| `timeout` | Network timeout during install |

## Training

```python
from pycompat_model import PyCompatModel

model = PyCompatModel.train_from_data("data.json")
model.save("./model")
```
