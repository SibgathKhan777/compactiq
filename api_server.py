"""
api_server.py — Production-ready standalone API for PyCompat model
===================================================================

Start:
    python api_server.py                     # defaults to ./model on port 8080
    python api_server.py --port 9000         # custom port
    python api_server.py --model ./my_model  # custom model path

Use from any project:
    import requests
    r = requests.post("http://localhost:8080/api/predict", json={
        "package": "boto3", "version": "1.42.49",
        "python_version": "3.12", "platform": "darwin_x86_64"
    })
    print(r.json())

Optional Oracle layer (see db.py): when ORACLE_USER / ORACLE_PASSWORD / ORACLE_DSN are set,
every /api/predict answer is logged to PREDICTIONS, observations are stored in OBSERVATIONS,
and /api/most-incompatible + /api/observations/promote run the PL/SQL procedures. Without
them, or while Oracle is unreachable, everything falls back to the JSON files exactly as before.
"""

import os
import sys
import json
import hmac
import argparse
from flask import Flask, request, jsonify
from flask_cors import CORS
import db
import json_fallback
import promote_observations as json_promotion
from pycompat_model import PyCompatModel
from validate import validate_install_code
from deploy_check import compare_local_vs_deploy
from observation_store import normalize_observation, append_observation, ObservationValidationError

app = Flask(__name__)
CORS(app)

model = None


def init_model(path=None):
    """Load the model into the module global. main() calls it, and so does wsgi.py, because a
    WSGI server imports this module without ever running main()."""
    global model
    path = path or os.environ.get("COMPACTIQ_MODEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
    model = PyCompatModel.load(path)
    return model


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predict compatibility for a single package.

    Request body:
        { "package": "boto3", "version": "1.42.49", "python_version": "3.12", "platform": "darwin_x86_64" }

    Response:
        { "is_compatible": true, "confidence": 0.997, "predicted_error_type": "none", ... }
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    required = ["package", "version", "python_version"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    result = model.predict(
        data["package"], data["version"],
        data["python_version"], data.get("platform", "darwin_x86_64")
    )
    # Audit log. Best effort: a no-op without Oracle, and it must never fail the request
    # (db.log_prediction already swallows errors; the guard is defence in depth).
    try:
        db.log_prediction(result, model_version=getattr(model, "MODEL_VERSION", None))
    except Exception as exc:
        app.logger.warning("prediction logging failed: %s: %s", type(exc).__name__, exc)
    return jsonify(result)


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction.

    Request body:
        { "queries": [
            { "package": "boto3", "version": "1.42.49", "python_version": "3.12" },
            { "package": "alembic", "version": "1.18.4", "python_version": "3.9" }
        ]}

    Response:
        { "results": [...], "count": 2 }
    """
    data = request.get_json()
    queries = data.get("queries", [])
    if not queries:
        return jsonify({"error": "queries array required"}), 400

    results = model.predict_batch(queries)
    return jsonify({"results": results, "count": len(results)})


@app.route("/api/recommend", methods=["POST"])
def recommend():
    """
    Get version recommendations.

    Request body:
        { "package": "alembic", "python_version": "3.9", "top_n": 5 }

    Response:
        { "recommendations": [...], "package": "alembic" }
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    pkg = data.get("package")
    pyver = data.get("python_version")
    if not pkg or not pyver:
        return jsonify({"error": "package and python_version required"}), 400

    recs = model.recommend(
        pkg, pyver,
        data.get("platform", "darwin_x86_64"),
        data.get("top_n", 5)
    )
    return jsonify({"recommendations": recs, "package": pkg, "python_version": pyver})


@app.route("/api/validate", methods=["POST"])
def validate():
    """
    Validate (and if needed, correct) LLM-generated `pip install` code -- the
    same contract as the middleware repo's /api/validate-llm-code, built from
    this repo's own ML model + live PyPI verification + joint dependency
    checking. An LLM second opinion is added automatically for packages the ML model
    is unsure about (needs GROQ_API_KEY); Docker is opt-in (docker_verify).

    Request body:
        { "code": "pip install torch==2.8.0 torchvision==0.17.0",
          "python_version": "3.12", "platform": "darwin_x86_64",
          "live": true, "docker_verify": false }

    docker_verify: when true, runs real `pip install` + `import` tests in
        Docker containers for anything that looks clean from metadata alone
        (linux_x86_64/linux_aarch64 targets only, requires a running Docker
        daemon). Catches failures no metadata check can see -- e.g. a package
        with a platform-universal wheel that transitively depends on
        something OS-locked. Slow (5-15s per package); off by default.

    use_llm: optional override. By default an LLM (via Groq, needs GROQ_API_KEY)
        is consulted automatically for any package the ML model is unsure about
        (outside the trained catalog, or a near-coin-flip prediction), surfaced
        as a labeled, unverified second opinion -- never as fact -- and real
        Docker verification is also run for that package regardless of
        docker_verify. Send false to disable, true to force it on.

    Response:
        { "original_code": ..., "corrected_code": ..., "risk_score": ...,
          "joint_dependency_conflicts": [...], "packages": [...] }
    """
    data = request.get_json()
    if not data or "code" not in data:
        return jsonify({"error": "JSON body with 'code' required"}), 400

    result = validate_install_code(
        data["code"],
        python_version=data.get("python_version", "3.12"),
        platform=data.get("platform", "darwin_x86_64"),
        model=model,
        live=data.get("live", True),
        docker_verify=data.get("docker_verify", False),
        use_llm=data.get("use_llm"),
    )
    return jsonify(result)


@app.route("/api/deploy-check", methods=["POST"])
def deploy_check():
    """
    Compares dependencies that work on your local machine against a deployment
    target (e.g. a Linux Docker container) and flags anything that would break
    only after deploying -- the "works on my machine" gap.

    Request body:
        { "code": "pip install torch==2.8.0", "python_version": "3.12",
          "local_platform": "darwin_arm64", "deploy_platform": "linux_x86_64" }
        Optional: "deploy_python_version" (if the deploy target pins a different
        Python version than local), "live": false (ML-only), "docker_verify": true
        (runs real `pip install` + `import` tests in Docker containers for the
        deploy side -- linux targets only, requires a running Docker daemon,
        slow at 5-15s/package, catches failures no metadata check can see),
        "use_llm" (optional override: by default an LLM second opinion plus real
        Docker verification are added automatically for any deploy-side package
        the ML model is unsure about, if GROQ_API_KEY is set; false disables).

    Response:
        { "safe_to_deploy": bool, "regressions": [...], "local": {...}, "deploy": {...} }
    """
    data = request.get_json()
    if not data or "code" not in data:
        return jsonify({"error": "JSON body with 'code' required"}), 400

    result = compare_local_vs_deploy(
        data["code"],
        python_version=data.get("python_version", "3.12"),
        local_platform=data.get("local_platform", "darwin_x86_64"),
        deploy_platform=data.get("deploy_platform", "linux_x86_64"),
        deploy_python_version=data.get("deploy_python_version"),
        model=model,
        live=data.get("live", True),
        docker_verify=data.get("docker_verify", False),
        use_llm=data.get("use_llm"),
    )
    return jsonify(result)


@app.route("/api/observations", methods=["POST"])
def observations():
    """
    Accepts one real-world compatibility observation from any caller (a user's
    machine, a CI run, another tool) -- a crowd-sourced supplement to data.json,
    which today is a fixed curated snapshot. Append-only: this route NEVER
    writes to data.json (or to PACKAGES). It stores the row in the OBSERVATIONS
    table when Oracle is configured, and otherwise (or if Oracle fails) appends
    to observations.jsonl, so a submission is never lost. A row only reaches the
    trained data after promotion applies the corroboration checks (live PyPI
    existence + reputation/agreement): promote_observations.py for the JSON
    path, the promote_observations procedure for Oracle.

    Request body:
        { "package": "torch", "version": "2.8.0", "python_version": "3.12",
          "platform": "linux", "arch": "x86_64", "outcome": "fail",
          "error_type": "build_error", "device_id_hash": "<opaque hash, not raw PII>",
          "observed_via": "auto" }
        "error_type" may be null (required-ish for "fail", ignored for "success").
        "observed_via" must be "auto" -- this only accepts a result an agent
        actually captured by running the install, never a self-reported opinion.

    Response:
        { "accepted": true, "id": "...", "platform_key": "linux_x86_64" | null,
          "stored_in": "oracle" | "jsonl" }
        A null platform_key means the (platform, arch) combo doesn't map to any
        platform this model has training data for -- the row is still stored,
        but can never be promoted into data.json.
    """
    data = request.get_json()
    try:
        record = normalize_observation(data or {})
    except ObservationValidationError as e:
        return jsonify({"error": str(e)}), 400

    stored_in = "jsonl"
    if db.is_configured():
        try:
            db.insert_observation(record)
            stored_in = "oracle"
        except Exception as exc:
            app.logger.warning("Oracle insert failed, storing in observations.jsonl instead: %s: %s",
                               type(exc).__name__, exc)
    if stored_in == "jsonl":
        append_observation(record)
    return jsonify({
        "accepted": True,
        "id": record["id"],
        "platform_key": record["platform_key"],
        "stored_in": stored_in,
    }), 201


def _optional_str(name, max_len=32):
    """A query-string value, with an empty string treated as absent."""
    value = request.args.get(name)
    if value is None or value == "":
        return None
    if len(value) > max_len:
        raise ValueError(f"{name} is too long")
    return value


@app.route("/api/most-incompatible", methods=["GET"])
def most_incompatible():
    """
    The packages that fail most often, per error type -- the most_incompatible_packages
    PL/SQL procedure when Oracle is available, the same ranking computed from data.json
    otherwise.

    Query string (all optional):
        error_type    only this error type (not "none"), e.g. no_wheel, build_error
        platform_key  only rows for this platform, e.g. linux_x86_64
        limit         rows per error type, 1-100 (default 10)

    Response:
        { "source": "oracle" | "json", "error_type": ..., "platform_key": ..., "limit": 10,
          "count": 7, "results": [ { "error_type", "package", "display_name", "failures",
                                     "total_tests", "failure_rate", "rank_in_type" }, ... ] }
        "oracle_unavailable": true is added when Oracle is configured but could not be used.
    """
    try:
        error_type = _optional_str("error_type")
        platform_key = _optional_str("platform_key")
        limit = int(request.args.get("limit", 10))
    except ValueError as exc:
        return jsonify({"error": f"bad query parameter: {exc}"}), 400
    if not 1 <= limit <= 100:
        return jsonify({"error": "limit must be between 1 and 100"}), 400
    if error_type == "none":
        return jsonify({"error": "error_type 'none' means compatible; pick a failure type"}), 400

    extra = {}
    source, results = "json", None
    if db.is_configured():
        try:
            results = db.most_incompatible(error_type, platform_key, limit)
            source = "oracle"
        except Exception as exc:
            app.logger.warning("Oracle query failed, answering from data.json: %s: %s", type(exc).__name__, exc)
            extra["oracle_unavailable"] = True
    if results is None:
        results = json_fallback.most_incompatible(error_type, platform_key, limit)
    return jsonify({"source": source, "error_type": error_type, "platform_key": platform_key,
                    "limit": limit, "count": len(results), "results": results, **extra})


@app.route("/api/observations/promote", methods=["POST"])
def promote():
    """
    Promote corroborated observations into the training data. ADMIN ONLY, because this
    changes what the model trains on: send the secret from the ADMIN_TOKEN environment
    variable in an X-Admin-Token header. If ADMIN_TOKEN isn't set the endpoint is disabled
    (503) rather than open.

    With Oracle: records PyPI verdicts for pending observations (network calls, so this can
    take a while with many pending rows), then runs the promote_observations procedure.
    Without Oracle, or if it is unreachable: runs promote_observations.py's JSON path.

    Request body (optional): { "dry_run": true } reports what would be promoted, writes nothing.

    Response: { "source": "oracle" | "json", "promoted": 3, "skipped": 5, "dry_run": false, ... }
    With dry_run, "promoted" is how many WOULD be promoted. "oracle_unavailable": true is added
    when Oracle is configured but the JSON path was used instead.
    """
    expected = os.environ.get("ADMIN_TOKEN", "")
    if not expected:
        return jsonify({"error": "promotion is disabled: set ADMIN_TOKEN on the server"}), 503
    supplied = request.headers.get("X-Admin-Token", "")
    if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        return jsonify({"error": "invalid or missing X-Admin-Token"}), 401

    body = request.get_json(silent=True) or {}
    dry_run = bool(body.get("dry_run", False))

    extra = {}
    if db.is_configured():
        try:
            return jsonify({"source": "oracle", **db.promote_observations(dry_run=dry_run)})
        except Exception as exc:
            app.logger.warning("Oracle promotion failed, using the JSON path: %s: %s", type(exc).__name__, exc)
            extra["oracle_unavailable"] = True
    result = json_promotion.promote(dry_run=dry_run, log=lambda *a, **k: None)
    # In a dry run promote() reports the would-be count under another key; both sources
    # answer "promoted" the same way: with dry_run it is how many WOULD be promoted.
    promoted = result.get("dry_run_would_promote", result.get("promoted", 0)) if dry_run else result.get("promoted", 0)
    return jsonify({"source": "json", "promoted": promoted,
                    "skipped": result.get("skipped", 0), "dry_run": dry_run, **extra})


@app.route("/api/packages", methods=["GET"])
def packages():
    """List all known packages and their versions."""
    return jsonify({
        "packages": sorted(model.package_versions.keys()),
        "count": len(model.package_versions)
    })


@app.route("/api/info", methods=["GET"])
def info():
    """Model information and metadata."""
    return jsonify({
        "model_name": model.MODEL_NAME,
        "model_version": model.MODEL_VERSION,
        "metadata": model.metadata,
        "total_packages": len(model.package_versions),
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "oracle": db.status()})


def main():
    parser = argparse.ArgumentParser(description="PyCompat API Server")
    parser.add_argument("--model", default="./model", help="Path to model directory")
    parser.add_argument("--port", type=int, default=8080, help="Port to run on")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    args = parser.parse_args()

    print(f"📦 Loading model from {args.model}...")
    init_model(args.model)

    print(f"\n🚀 PyCompat API running at http://localhost:{args.port}")
    print(f"\n   Endpoints:")
    print(f"   POST /api/predict        — Single prediction")
    print(f"   POST /api/predict/batch   — Batch predictions")
    print(f"   POST /api/recommend       — Version recommendations")
    print(f"   POST /api/validate        — Validate + auto-correct pip install code")
    print(f"   POST /api/deploy-check    — Compare local vs. deployment-target compatibility")
    print(f"   POST /api/observations    — Submit a real-world compatibility observation")
    print(f"   POST /api/observations/promote — Promote corroborated observations (needs ADMIN_TOKEN)")
    print(f"   GET  /api/most-incompatible — Worst packages per error type")
    print(f"   GET  /api/packages        — List packages")
    print(f"   GET  /api/info            — Model info")
    print(f"   GET  /api/health          — Health check\n")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
