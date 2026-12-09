"""
load_oracle.py - import the JSON files into Oracle.

    data.json            -> PACKAGES           (MERGE on row_key, so re-running refreshes, never duplicates)
    observations.jsonl   -> OBSERVATIONS       (insert-if-absent: a stored observation is never overwritten,
                                                and rows already promoted in the JSON path stay promoted)
    reputation_store.json-> DEVICE_REPUTATION  (insert-if-absent: Oracle's own scores win)

Usage:
    python load_oracle.py                       load everything that exists
    python load_oracle.py --init                apply schema.sql and plsql/*.sql first
    python load_oracle.py --dry-run             parse and validate only; never connects
    python load_oracle.py --data other.json --observations other.jsonl --reputation other.json

Mapping notes:
  * packages are keyed by name_canon|version|python_version|platform (PEP 503 canonical name).
    data.json has no duplicate keys, but if a file ever did, the 2nd occurrence becomes
    key#2 (and so on) in file order, so loading stays deterministic and lossless.
  * a data.json row whose snippet starts with "[crowd-reported]" was appended by the JSON
    promotion script, so it is loaded with source = 'crowd'
  * Oracle stores '' as NULL: the empty snippets on successful rows load as NULL
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime

from packaging.utils import canonicalize_name

import db
from observation_store import OBSERVATIONS_FILE, read_observations

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data.json")
REPUTATION_FILE = os.path.join(HERE, "reputation_store.json")
CROWD_PREFIX = "[crowd-reported]"
BATCH_SIZE = 1000

_MERGE_PACKAGE = """
    MERGE INTO packages p
    USING (SELECT :row_key AS row_key, :name AS name, :name_canon AS name_canon,
                  :version AS version, :python_version AS python_version,
                  :platform_key AS platform_key, :install_success AS install_success,
                  :import_success AS import_success, :error_type AS error_type,
                  :error_log_snippet AS error_log_snippet, :observed_at AS observed_at,
                  :source AS source
             FROM dual) s
       ON (p.row_key = s.row_key)
     WHEN MATCHED THEN UPDATE SET
          p.install_success = s.install_success, p.import_success = s.import_success,
          p.error_type = s.error_type, p.error_log_snippet = s.error_log_snippet,
          p.observed_at = s.observed_at
     WHEN NOT MATCHED THEN INSERT
          (row_key, name, name_canon, version, python_version, platform_key,
           install_success, import_success, error_type, error_log_snippet, observed_at, source)
          VALUES (s.row_key, s.name, s.name_canon, s.version, s.python_version, s.platform_key,
                  s.install_success, s.import_success, s.error_type, s.error_log_snippet,
                  s.observed_at, s.source)
"""

_MERGE_OBSERVATION = """
    MERGE INTO observations o
    USING (SELECT :observation_id AS observation_id, :name AS name, :name_canon AS name_canon,
                  :version AS version, :python_version AS python_version, :os_name AS os_name,
                  :arch AS arch, :platform_key AS platform_key, :outcome AS outcome,
                  :error_type AS error_type, :device_id_hash AS device_id_hash,
                  :observed_via AS observed_via, :received_at AS received_at,
                  :promoted AS promoted, :promoted_at AS promoted_at
             FROM dual) s
       ON (o.observation_id = s.observation_id)
     WHEN NOT MATCHED THEN INSERT
          (observation_id, name, name_canon, version, python_version, os_name, arch,
           platform_key, outcome, error_type, device_id_hash, observed_via,
           received_at, promoted, promoted_at)
          VALUES (s.observation_id, s.name, s.name_canon, s.version, s.python_version,
                  s.os_name, s.arch, s.platform_key, s.outcome, s.error_type,
                  s.device_id_hash, s.observed_via, s.received_at, s.promoted, s.promoted_at)
"""

_MERGE_REPUTATION = """
    MERGE INTO device_reputation d
    USING (SELECT :device_id_hash AS device_id_hash, :score AS score FROM dual) s
       ON (d.device_id_hash = s.device_id_hash)
     WHEN NOT MATCHED THEN INSERT (device_id_hash, score) VALUES (s.device_id_hash, s.score)
"""


# --------------------------------------------------------------------------
# row -> bind-variable mapping (pure functions, no database needed)
# --------------------------------------------------------------------------

def package_binds(row, seen):
    """Bind dict for one data.json row. `seen` is a Counter shared across the whole file."""
    canon = canonicalize_name(row["package"])
    natural = f"{canon}|{row['version']}|{row['python_version']}|{row['platform']}"
    seen[natural] += 1
    row_key = natural if seen[natural] == 1 else f"{natural}#{seen[natural]}"
    snippet = row.get("error_log_snippet") or None
    stamp = row.get("timestamp")
    return {
        "row_key": row_key[:400],
        "name": str(row["package"])[:200],
        "name_canon": canon[:200],
        "version": str(row["version"])[:64],
        "python_version": str(row["python_version"])[:8],
        "platform_key": str(row["platform"])[:32],
        "install_success": int(bool(row["install_success"])),
        "import_success": int(bool(row["import_success"])),
        "error_type": str(row["error_type"])[:32],
        "error_log_snippet": snippet[:1000] if snippet else None,
        "observed_at": datetime.fromisoformat(stamp) if stamp else None,
        "source": "crowd" if snippet and snippet.startswith(CROWD_PREFIX) else "curated",
    }


def build_package_binds(rows):
    seen = Counter()
    binds = []
    for i, row in enumerate(rows):
        try:
            binds.append(package_binds(row, seen))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"data row {i}: {type(exc).__name__}: {exc}") from exc
    return binds


def build_observation_binds(records):
    binds = []
    for i, rec in enumerate(records):
        try:
            binds.append(db.observation_binds(rec))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"observation {i}: {type(exc).__name__}: {exc}") from exc
    return binds


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _count(conn, table):
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        return cur.fetchone()[0]


def _merge_in_batches(conn, sql, binds, batch_size=BATCH_SIZE):
    with conn.cursor() as cur:
        for start in range(0, len(binds), batch_size):
            cur.executemany(sql, binds[start:start + batch_size])


def _load(conn, table, sql, binds):
    before = _count(conn, table)
    _merge_in_batches(conn, sql, binds)
    conn.commit()
    inserted = _count(conn, table) - before
    return {"rows_in_file": len(binds), "inserted": inserted, "already_present_or_updated": len(binds) - inserted}


def load_packages(conn, rows):
    return _load(conn, "packages", _MERGE_PACKAGE, build_package_binds(rows))


def load_observations(conn, records):
    return _load(conn, "observations", _MERGE_OBSERVATION, build_observation_binds(records))


def load_reputation(conn, mapping):
    binds = [{"device_id_hash": str(k)[:128], "score": int(v)} for k, v in mapping.items()]
    return _load(conn, "device_reputation", _MERGE_REPUTATION, binds)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(data_path=DATA_FILE, observations_path=OBSERVATIONS_FILE, reputation_path=REPUTATION_FILE,
        dry_run=False, init=False):
    """Load whatever exists. Everything is parsed and validated BEFORE the database is touched."""
    rows = _read_json(data_path) if os.path.exists(data_path) else None
    records = read_observations(observations_path) if os.path.exists(observations_path) else None
    reputation = _read_json(reputation_path) if os.path.exists(reputation_path) else None

    package_binds_ = build_package_binds(rows) if rows is not None else None
    observation_binds_ = build_observation_binds(records) if records is not None else None

    summary = {
        "packages": None if rows is None else {"rows_in_file": len(rows), "file": data_path},
        "observations": None if records is None else {"rows_in_file": len(records), "file": observations_path},
        "device_reputation": None if reputation is None else {"rows_in_file": len(reputation), "file": reputation_path},
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if init:
        db.init_schema()
    with db.connection() as conn:
        # observations first: PACKAGES.observation_id references it
        if observation_binds_ is not None:
            summary["observations"].update(_load(conn, "observations", _MERGE_OBSERVATION, observation_binds_))
        if reputation is not None:
            summary["device_reputation"].update(load_reputation(conn, reputation))
        if package_binds_ is not None:
            summary["packages"].update(_load(conn, "packages", _MERGE_PACKAGE, package_binds_))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Load data.json / observations.jsonl / reputation_store.json into Oracle")
    ap.add_argument("--data", default=DATA_FILE)
    ap.add_argument("--observations", default=OBSERVATIONS_FILE)
    ap.add_argument("--reputation", default=REPUTATION_FILE)
    ap.add_argument("--init", action="store_true", help="apply schema.sql and plsql/*.sql first")
    ap.add_argument("--dry-run", action="store_true", help="parse and validate only; never connects")
    args = ap.parse_args(argv)
    try:
        summary = run(args.data, args.observations, args.reputation, dry_run=args.dry_run, init=args.init)
    except (db.DbError, ValueError) as exc:
        print(f"load failed: {exc}", file=sys.stderr)
        return 1
    for table in ("packages", "observations", "device_reputation"):
        info = summary[table]
        if info is None:
            print(f"{table:<18}no input file, skipped")
        elif summary["dry_run"]:
            print(f"{table:<18}{info['rows_in_file']} rows parsed OK (dry run, nothing written)")
        else:
            print(f"{table:<18}{info['rows_in_file']} in file: {info['inserted']} inserted, "
                  f"{info['already_present_or_updated']} already present or refreshed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
