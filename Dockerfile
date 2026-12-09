# CompactIQ API (api_server.py) behind gunicorn.
#
#   docker build -t compactiq-api .
#   docker run --rm -p 8080:8080 compactiq-api                      # JSON files only, no database
#   docker run --rm -p 8080:8080 \
#       -e ORACLE_USER=... -e ORACLE_PASSWORD=... -e ORACLE_DSN=dbhost:1521/service \
#       -e ADMIN_TOKEN=... compactiq-api                            # with Oracle
#   Autonomous Database: also  -v /path/to/unzipped/wallet:/wallet:ro -e ORACLE_WALLET_DIR=/wallet
#                        and use the tnsnames.ora alias as ORACLE_DSN.
#
# First run against an empty database:  docker run --rm --env-file .env compactiq-api python db.py init
#                                       docker run --rm --env-file .env compactiq-api python load_oracle.py
#
# Secrets are NEVER baked into the image (.env and wallets are in .dockerignore): pass them at run time.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# dependencies first, so code edits don't invalidate this layer
COPY requirements.txt requirements-oracle.txt ./
RUN pip install -r requirements.txt -r requirements-oracle.txt gunicorn

COPY . .

# run as a normal user; /app must stay writable for the observations.jsonl fallback
RUN useradd --create-home --uid 10001 compactiq && chown -R compactiq /app
USER compactiq

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4).status == 200 else 1)"

# 2 workers, each loading the model once. The long timeout is for POST /api/observations/promote,
# which makes live PyPI lookups for every pending observation.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "300", "--access-logfile", "-", "wsgi:app"]
