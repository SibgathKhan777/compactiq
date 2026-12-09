# 🧬 CompactIQ (PyCompat)

**An AI-Powered Python Package Compatibility Prediction Engine**

CompactIQ (also referred to as PyCompat) is a complete machine learning system designed to predict whether a specific Python package version will successfully install and import on a given system architecture and Python version.

If a package is incompatible, the model predicts the exact **Error Type** (e.g., `no_wheel`, `abi_mismatch`, `import_error`). It can also rank and recommend the best alternative versions of a package for your system.

---

## 🪟 Run the demo on Windows

**What you need**
| Requirement | Needed for | Notes |
|---|---|---|
| **Python 3.10 – 3.13** | everything | Install from <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**. Python 3.14+ will not work yet. |
| **Git** (optional) | checking a GitHub repo by link | <https://git-scm.com/download/win> – without it you can still check a folder on your disk |
| **Docker Desktop** (optional) | the "verify with real Docker installs" option | Must be running, in *Linux containers* mode. First run downloads an image (about a minute). |
| **Groq API key** (optional) | the "ask an LLM about unknown packages" option | Free at <https://console.groq.com>. Use your own key. |

### 1. One-time setup
Unzip the folder, open **Command Prompt** (or PowerShell) inside it, and run:
```bat
setup_windows.bat
```
That creates a virtual environment and installs the dependencies. Manual equivalent:
```bat
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

### 2. Option A – Web dashboard
```bat
run_dashboard.bat
```
Wait about 15 seconds until you see `Running on http://127.0.0.1:5050`, then open **http://localhost:5050**.
Tabs: **Predict**, **Recommend**, **Analytics**, **Packages**, **Deploy Check**, plus the chat-style *Dependency Assistant*.

Try this in **Deploy Check** (the box is pre-filled): local machine *Windows*, deploy target *AWS EC2*, click **Check Deploy Compatibility**. `pywin32` gets flagged as Windows-only and fixed with a platform marker.

Try this in the **Dependency Assistant**: paste `pip install torch==2.8.0 torchvision==0.17.0`, or just describe a project, e.g. `I am building a web scraper`.

### 3. Option B – Interactive command line
```bat
run_cli.bat
```
It shows your system, then asks for a project. Give it a folder on your disk, or a GitHub repo (needs Git):
```
Project path or GitHub repo: SibgathKhan777/nomeshops-sample
```
That repo is a ready-made demo: a stale `numpy` pin and `psycopg2` get fixed, and a typo'd package (`reqests`) is reported as unfixable instead of being guessed at.
It is a dry run first – nothing is written unless you answer `y` to the apply question (and every changed file gets a `.bak` backup).

### 4. Option C – One command, no questions
```bat
venv\Scripts\activate.bat
python fix_project_requirements.py C:\path\to\your\project --deploy-target linux_x86_64
python fix_project_requirements.py C:\path\to\your\project --deploy-target linux_x86_64 --apply
python fix_project_requirements.py SibgathKhan777/nomeshops-sample --deploy-target linux_x86_64
```
Useful flags: `--docker-verify` (real container installs, for every package), `--no-llm` (never ask the LLM), `--deploy-target linux_aarch64 | win_amd64`, `--pattern "requirements-dev.txt"`, `--json`.
It only changes exact `package==version` pins; ranges like `>=` are left alone on purpose.

### 5. Optional – automatic LLM second opinion
There is no button for it. When the ML model is **not sure** about a package (it has never seen it, or its prediction is close to a coin flip), CompactIQ asks an LLM and shows the answer labelled *unverified*, and also runs a real Docker install for that package if Docker is available. This only happens if you add a key:
```bat
copy .env.example .env
notepad .env
```
Paste your key after `GROQ_API_KEY=` and save. Without a key this step is skipped silently. Never share your `.env`.

### 6. Optional – standalone REST API (no UI)
```bat
venv\Scripts\activate.bat
python api_server.py --port 8080
curl http://localhost:8080/api/health
```

### Troubleshooting
- **`python` is not recognized** – reinstall Python with *Add to PATH* ticked, or use `py -3` instead of `python`.
- **PowerShell blocks `activate`** – use Command Prompt, or run the `.bat` files, which avoid activation.
- **Port 5050 already in use** – close the other window running the dashboard, or find the process: `netstat -ano | findstr 5050`.
- **`pip install` fails** – check `python --version` is 3.10–3.13.
- **Garbled symbols in the console** – harmless; the `.bat` files already set `PYTHONUTF8=1`.
- **Docker option shows a warning** – Docker Desktop is not running, or is in Windows-containers mode; switch to Linux containers.

---

## 🚀 Features
- **Compatibility classifier (Random Forest) and error-type classifier (Gradient Boosting)**, measured three ways. Accuracy depends heavily on how the test set is chosen, so all three are shown. Full tables, confusion matrices, per-error-type metrics and an error analysis are in [EVAL_REPORT.md](EVAL_REPORT.md); regenerate them with `python eval_temporal_holdout.py`.

  | Evaluation | What it measures | Compatibility accuracy | Incompatible recall / precision | Error-type accuracy | Trivial baseline (always "compatible" / always `none`) |
  |---|---|---|---|---|---|
  | **In-distribution** (random row split) | packages the model saw in training | 97.1% | 0.849 / 0.994 | 97.9% | 81.4% |
  | **Unseen versions** (newest ~20% of each package's versions held out) | new releases of known packages | 96.6% | 0.856 / 0.967 | 95.8% | 80.3% |
  | **Unseen packages** (40 whole packages held out) | packages never seen in training | 87.7% | 0.092 / 0.275 | 86.2% | 89.3% |

  The 97.1% this README used to lead with is the in-distribution row (the 98.4% error-type figure it also quoted is not reproduced by the current data and model, which give 97.9% on that split). **Unseen-package performance is weak and highly variable (incompatible-class recall 0.38 ± 0.15 across 25 grouped splits; the single published split above was an unlucky draw).** That one split (40 held-out packages, 10.7% of its test rows incompatible) found 11 of 120 incompatible rows; repeated over 25 package-grouped splits the model averages recall 0.38 ± 0.15, precision 0.68 ± 0.19 and 84.9% accuracy against 81.4% for always answering "compatible". "Incompatible" is the minority class, so accuracy alone flatters the model. The grouped cross-validation, including the experiments that did not help (class weighting, three extra features), is section 7 of [EVAL_REPORT.md](EVAL_REPORT.md); regenerate it with `python eval_grouped_cv.py`. These are fixed-seed splits on a dataset that is almost entirely macOS Intel (`darwin_x86_64`); see the caveats in the report.
- **Optional recall setting (off by default).** Set `COMPACTIQ_INCOMPAT_THRESHOLD=0.36` (in `.env` or the environment) to flag a combination as incompatible when the model's probability of "incompatible" is at least 0.36 instead of 0.5. In grouped cross-validation on unseen packages this raised incompatible recall from 0.38 to 0.51 at a precision cost of 0.11 (0.68 to 0.57). **It has not been tested on already-seen packages or versions**, so leave it unset unless you want that trade-off; a value outside (0, 1) is rejected at startup, and when it is on every prediction carries an `incompat_threshold` field.
- **Flask REST API**: Production-ready API server to integrate predictions anywhere.
- **Web Dashboard**: Premium dark-themed UI with interactive analytics and a compatibility checker.
- **Hugging Face Hub**: Supports one-click download/upload to huggingface (`sibbbuu/pycompat-model`).

## 💻 Quick Start

### 1. Installation
Install the required dependencies:
```bash
pip install -r requirements.txt
```
Or install the local package directly:
```bash
pip install -e .
```

### 2. Start the API Server
Run the production REST API to serve predictions (defaults to port 8080):
```bash
python api_server.py --port 8080
```

### 3. Start the Web Dashboard
Launch the premium interactive dashboard to visualize stats and manually test versions:
```bash
python app.py
```
*Visit `http://localhost:5050` in your browser.*

### 4. CLI Usage
You can test predictions directly from the terminal without starting a server:
```bash
# General predict format:
# python pycompat_model.py predict <model_dir> <package> <version> <python_ver>
python pycompat_model.py predict ./model boto3 1.42.49 3.12

# Get recommendations for the best versions:
python pycompat_model.py recommend ./model alembic 3.9
```

---

## 🗄️ Oracle Database layer (optional)

An optional [python-oracledb](https://python-oracledb.readthedocs.io) layer stores the dataset, the observations and an audit log of every prediction in Oracle, and runs the ranking and promotion logic as PL/SQL. **Nothing depends on it**: without the settings below, or while the database is unreachable, every endpoint falls back to the JSON files exactly as before.

| File | Role |
|---|---|
| `schema.sql` | `PACKAGES` (the `data.json` rows, plus promoted ones), `PREDICTIONS` (log of every `/api/predict` answer), `OBSERVATIONS` (crowd reports), `DEVICE_REPUTATION` (the per-device score `promote_observations.py` keeps in JSON), with keys, constraints and indexes |
| `db.py` | pooled connections, settings from `.env` (wallet supported), a 30 s circuit breaker so a dead database can't stall requests |
| `load_oracle.py` | imports `data.json`, `observations.jsonl`, `reputation_store.json`; safe to re-run |
| `plsql/most_incompatible_packages.sql` | worst packages per error type |
| `plsql/promote_observations.sql` | the trust gates of `promote_observations.py` (platform, rate limit, PyPI existence, wheel/sdist conflict, reputation or agreement) as one transaction |
| `json_fallback.py` | the same ranking computed from `data.json`, used when Oracle isn't available |

**Setup**
```bash
pip install -r requirements-oracle.txt
cp .env.example .env        # fill in ORACLE_USER, ORACLE_PASSWORD, ORACLE_DSN (+ ORACLE_WALLET_DIR for Autonomous DB)
python db.py init           # creates the tables and procedures; safe to re-run
python load_oracle.py       # loads data.json (and observations.jsonl / reputation_store.json if present)
python db.py status         # connectivity check and row counts
python api_server.py        # now logs predictions and serves the endpoints below from Oracle
```

**Endpoints it adds**
- `GET /api/most-incompatible?error_type=&platform_key=&limit=` calls `most_incompatible_packages` (the response says `"source": "oracle"` or `"json"`).
- `POST /api/observations/promote` runs promotion. **Admin only**: send the `ADMIN_TOKEN` environment variable's value in an `X-Admin-Token` header; with no `ADMIN_TOKEN` set the endpoint is disabled. Body `{"dry_run": true}` reports without writing.
- `POST /api/observations` stores into `OBSERVATIONS` when Oracle is configured, and into `observations.jsonl` otherwise (or if Oracle fails), so a submission is never lost. After an outage, `python load_oracle.py` imports what landed in the JSONL.
- `POST /api/predict` is unchanged for callers; each result is also inserted into `PREDICTIONS` (best effort: a database failure never affects the response).

**Differences between the PL/SQL and `promote_observations.py`** (deliberate): agreement is counted per canonical package name, so `Requests` and `requests` corroborate each other; and a failure reported with error type `none` is stored as `unknown_error` rather than as a compatible row. PyPI is queried by `db.corroborate_observations()` (the database makes no network calls) before the procedure runs.

**Tests**
```bash
pip install -r requirements-dev.txt
pytest                                   # mocked, needs no database
# against a throwaway real Oracle (DROPS AND RECREATES the tables in that schema):
docker run -d -p 1521:1521 -e ORACLE_PASSWORD=sys_pw -e APP_USER=compactiq -e APP_USER_PASSWORD=app_pw gvenzl/oracle-free:slim-faststart
ORACLE_TEST_USER=compactiq ORACLE_TEST_PASSWORD=app_pw ORACLE_TEST_DSN=localhost:1521/FREEPDB1 ORACLE_TEST_CONFIRM_RESET=yes pytest tests/test_oracle_integration.py
```

**Docker** (the image contains no secrets; pass them at run time)
```bash
docker build -t compactiq-api .
docker run --rm -p 8080:8080 compactiq-api                                   # JSON fallback only
docker run --rm -p 8080:8080 --env-file .env compactiq-api                   # with Oracle
```

## 🌐 API Endpoints
When the API is running, the following REST endpoints are available:

- `POST /api/predict` — Check compatibility for a specific package version.
- `POST /api/predict/batch` — Send an array of configurations to test at once.
- `POST /api/recommend` — Pass a package and Python version to get a ranked list of versions.
- `POST /api/validate` — Validate (and auto-correct) a whole `pip install` line: ML prediction + live PyPI verification + joint dependency conflict checking across every package, with a risk score and explanation. See below.
- `GET /api/info` — Fetch model metrics and accuracy stats.
- `GET /api/packages` — Browse the list of supported pip packages.
- `GET /api/most-incompatible` — Worst packages per error type (Oracle procedure, or `data.json` fallback). See the Oracle section.
- `POST /api/observations` — Submit a real-world install result; `POST /api/observations/promote` promotes corroborated ones (admin token).

### `POST /api/validate`

Validates every `package==version` pin in a snippet of `pip install` code — not just individually, but against each other (do the pinned versions violate each other's declared dependencies?) and against live PyPI (does the version actually exist, does a wheel exist for this platform/Python combo?). Returns a risk score, a plain-language explanation, and a corrected install line.

```bash
curl -X POST http://localhost:8080/api/validate \
  -H "Content-Type: application/json" \
  -d '{
    "code": "pip install alembic==1.18.4 SQLAlchemy==1.0.0",
    "python_version": "3.12",
    "platform": "darwin_x86_64"
  }'
```

```json
{
  "original_code": "pip install alembic==1.18.4 SQLAlchemy==1.0.0",
  "corrected_code": "pip install alembic==1.18.4 SQLAlchemy==2.0.42",
  "changed": true,
  "risk_score": 1.0,
  "joint_dependency_conflicts": [
    {
      "from_package": "alembic",
      "depends_on": "SQLAlchemy",
      "required_specifier": ">=1.4.23",
      "pinned_version": "1.0.0",
      "satisfied": false
    }
  ],
  "packages": [ { "package": "alembic", "is_clean": true, "..." : "..." },
                { "package": "SQLAlchemy", "is_clean": false, "explanation": "...", "..." : "..." } ]
}
```

Set `"live": false` in the request body to skip the live PyPI calls and get an ML-only response (useful offline).

### Standalone modules behind `/api/validate`

These can also be run directly, without the API server:

- `live_verify.py` — checks a package/version against PyPI right now (does it exist, is there a wheel for this platform + Python version). Fills the gap where the trained model can only reflect what was true in `data.json` at training time.
  ```bash
  python live_verify.py boto3 1.42.49 3.12 darwin_x86_64
  ```
- `dependency_conflicts.py` — checks a batch of pinned packages against each other's real PyPI-declared `requires_dist`, catching cross-package conflicts a single-package classifier can't see.
  ```bash
  python dependency_conflicts.py 3.12 alembic 1.18.4 SQLAlchemy 1.0.0
  ```
- `eval_temporal_holdout.py` — evaluates on rows the model never trained on (random split vs unseen versions vs unseen packages) and reports incompatible-class precision/recall/F1, confusion matrices, per-error-type metrics, two trivial baselines, and the most confident mistakes on unseen packages. Writes `eval_report.json` and `EVAL_REPORT.md`.
- `eval_grouped_cv.py` — repeats the unseen-package test over 25 package-grouped cross-validation splits, reports mean ± std for incompatible-class recall/precision/F1, and tries class weighting, extra features and threshold tuning (results in section 7 of `EVAL_REPORT.md`). Uses only `data.json`; never modifies the shipped model.
  ```bash
  python eval_temporal_holdout.py data.json
  ```

## 🤝 Contributing
Contributions are welcome. Please ensure that modifying the dataset (`data.json`) triggers a successful retraining. By default, `app.py` actively monitors `data.json` and automatically retrains the model in the background when changes are detected!
