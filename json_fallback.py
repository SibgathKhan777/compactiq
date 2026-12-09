"""
json_fallback.py - the JSON-file equivalent of the Oracle procedures, used whenever Oracle
isn't configured or can't be reached, so every endpoint keeps working without a database.

most_incompatible() reproduces plsql/most_incompatible_packages.sql row for row: same
filters, same ranking (failures, then failure rate, then canonical name), same half-up
rounding of the rate, same output keys. tests/test_oracle_integration.py checks the two
against each other on the real data.json.

Promotion has no function here: the JSON path for that is promote_observations.py itself.
"""

import json
import os
import threading
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

from packaging.utils import canonicalize_name

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data.json")

_cache = {"path": None, "mtime": None, "rows": None}
_cache_lock = threading.Lock()


def load_rows(path=DATA_FILE):
    """data.json rows, re-read only when the file's modification time changes."""
    mtime = os.path.getmtime(path)
    with _cache_lock:
        if _cache["path"] != path or _cache["mtime"] != mtime:
            with open(path, encoding="utf-8") as f:
                _cache.update(path=path, mtime=mtime, rows=json.load(f))
        return _cache["rows"]


def _rate(failures, total):
    """failures / total rounded half-up to 4 places, like Oracle's ROUND (Python's round()
    is half-to-even, which disagrees on exact ties such as 1/32)."""
    return float((Decimal(failures) / Decimal(total)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def most_incompatible(error_type=None, platform_key=None, limit=10, rows=None):
    """Top `limit` packages per error type by failures with that type, then rate, then name."""
    limit = max(1, min(int(limit), 100))
    rows = load_rows() if rows is None else rows

    totals, failures, display = Counter(), Counter(), {}
    for r in rows:
        if platform_key is not None and r["platform"] != platform_key:
            continue
        canon = canonicalize_name(r["package"])
        totals[canon] += 1
        compatible = r["install_success"] and r["import_success"]
        if compatible or r["error_type"] == "none":
            continue
        if error_type is not None and r["error_type"] != error_type:
            continue
        key = (r["error_type"], canon)
        failures[key] += 1
        display[key] = min(display.get(key, r["package"]), r["package"])

    by_type = {}
    for (etype, canon), n in failures.items():
        by_type.setdefault(etype, []).append((canon, n))

    result = []
    for etype in sorted(by_type):
        ranked = sorted(by_type[etype],
                        key=lambda cn: (-cn[1], -Fraction(cn[1], totals[cn[0]]), cn[0]))
        for rank, (canon, n) in enumerate(ranked[:limit], start=1):
            result.append({
                "error_type": etype,
                "package": canon,
                "display_name": display[(etype, canon)],
                "failures": n,
                "total_tests": totals[canon],
                "failure_rate": _rate(n, totals[canon]),
                "rank_in_type": rank,
            })
    return result
