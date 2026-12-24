"""Quality checks from the contract, evaluated on the silver *candidate* before anything is published.

This is the "audit" step of write-audit-publish. A check result carries counts
and, for non-PII categorical columns only, the unexpected values (their domain
is metadata, not records), which is exactly what an agent needs to decide
between "standardize these values" and "extend the accepted list".
"""

from __future__ import annotations

import re
from typing import Any

import duckdb

from .transforms import EMAIL_IN_TEXT, PHONE_IN_TEXT
from .util import jsonable, qident, qlit

CHECK_DOCS: dict[str, str] = {
    "not_null": "column must not be NULL. Params: column, mostly (share of rows that must pass, default 1.0).",
    "unique": "columns (list) must be unique across the batch.",
    "accepted_values": "column must be one of values (list). Params: column, values, mostly.",
    "range": "numeric column must lie within [min, max] (either bound optional). Params: column, min, max, mostly.",
    "regex": "text column must match an RE2 pattern. Params: column, pattern, mostly.",
    "no_pii": "free-text column must not contain email addresses or phone numbers. Params: column.",
}

_ID = re.compile(r"^[a-z0-9_]{1,64}$")


def validate_check(check: dict[str, Any]) -> None:
    kind = check.get("type")
    if kind not in CHECK_DOCS:
        raise ValueError(f"unknown check type {kind!r}; available: {sorted(CHECK_DOCS)}")
    if not _ID.match(str(check.get("id", ""))):
        raise ValueError("check 'id' must be snake_case (a-z, 0-9, _)")
    if check.get("severity", "error") not in ("error", "warn"):
        raise ValueError("severity must be 'error' or 'warn'")
    mostly = check.get("mostly", 1.0)
    if not isinstance(mostly, (int, float)) or not 0 < mostly <= 1:
        raise ValueError("mostly must be in (0, 1]")
    if kind == "unique":
        if not isinstance(check.get("columns"), list) or not check["columns"]:
            raise ValueError("unique needs 'columns' (list)")
    elif not check.get("column"):
        raise ValueError(f"{kind} needs 'column'. {CHECK_DOCS[kind]}")
    if kind == "accepted_values" and (not isinstance(check.get("values"), list) or not check["values"]):
        raise ValueError("accepted_values needs 'values' (non-empty list)")
    if kind == "range" and check.get("min") is None and check.get("max") is None:
        raise ValueError("range needs 'min' and/or 'max'")
    if kind == "regex" and not isinstance(check.get("pattern"), str):
        raise ValueError("regex needs 'pattern'")


def run_checks(con: duckdb.DuckDBPyConnection, view: str, checks: list[dict[str, Any]],
               pii: set[str]) -> list[dict[str, Any]]:
    columns = {r[0]: r[1] for r in con.execute(f"DESCRIBE {view}").fetchall()}
    total = int(con.execute(f"SELECT COUNT(*) FROM {view}").fetchall()[0][0])
    results = []
    for check in checks:
        results.append(_run_one(con, view, check, columns, total, pii))
    return results


def _run_one(con, view: str, check: dict[str, Any], columns: dict[str, str], total: int,
             pii: set[str]) -> dict[str, Any]:
    kind = check["type"]
    mostly = float(check.get("mostly", 1.0))
    base = {"id": check["id"], "type": kind, "severity": check.get("severity", "error"), "mostly": mostly,
            "total": total}
    needed = check.get("columns") or [check.get("column")]
    missing = [c for c in needed if c not in columns]
    if missing:
        return {**base, "passed": False, "failing": total, "error": f"column(s) {missing} not present in batch"}
    details: dict[str, Any] = {}
    if total == 0:
        return {**base, "column": check.get("column"), "passed": True, "failing": 0, "failing_pct": 0.0}

    if kind == "not_null":
        c = qident(check["column"])
        failing = con.execute(f"SELECT COUNT(*) FROM {view} WHERE {c} IS NULL").fetchall()[0][0]
    elif kind == "unique":
        keys = ", ".join(qident(k) for k in check["columns"])
        dup_keys, dup_rows = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM(n), 0) FROM (SELECT {keys}, COUNT(*) AS n FROM {view} "
            f"GROUP BY {keys} HAVING COUNT(*) > 1)").fetchall()[0]
        failing = int(dup_rows)
        details = {"duplicate_keys": int(dup_keys), "rows_in_duplicate_groups": int(dup_rows)}
    elif kind == "accepted_values":
        c = qident(check["column"])
        allowed = ", ".join(qlit(v) for v in check["values"])
        failing = con.execute(
            f"SELECT COUNT(*) FROM {view} WHERE {c} IS NOT NULL AND CAST({c} AS VARCHAR) NOT IN ({allowed})"
        ).fetchall()[0][0]
        if failing and check["column"] not in pii:
            rows = con.execute(
                f"SELECT CAST({c} AS VARCHAR) AS v, COUNT(*) FROM {view} WHERE {c} IS NOT NULL AND "
                f"CAST({c} AS VARCHAR) NOT IN ({allowed}) GROUP BY 1 ORDER BY 2 DESC LIMIT 12").fetchall()
            details = {"unexpected_values": {r[0]: int(r[1]) for r in rows}}
        elif failing:
            details = {"unexpected_values": "hidden (PII column)"}
    elif kind == "range":
        c = qident(check["column"])
        if not any(t in columns[check["column"]].upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")):
            return {**base, "column": check["column"], "passed": False, "failing": total,
                    "error": f"range check needs a numeric column; {check['column']} is {columns[check['column']]} "
                             f"(add a cast rule first)"}
        conds = []
        if check.get("min") is not None:
            conds.append(f"{c} < {qlit(check['min'])}")
        if check.get("max") is not None:
            conds.append(f"{c} > {qlit(check['max'])}")
        failing = con.execute(f"SELECT COUNT(*) FROM {view} WHERE {' OR '.join(conds)}").fetchall()[0][0]
        if check["column"] not in pii:
            lo, hi, mean = con.execute(f"SELECT MIN({c}), MAX({c}), AVG({c}) FROM {view}").fetchall()[0]
            details = {"observed_min": jsonable(lo), "observed_max": jsonable(hi), "observed_mean": jsonable(mean),
                       "below_min": con.execute(f"SELECT COUNT(*) FROM {view} WHERE {conds[0]}").fetchall()[0][0]
                       if check.get("min") is not None else 0}
    elif kind == "regex":
        c = qident(check["column"])
        failing = con.execute(
            f"SELECT COUNT(*) FROM {view} WHERE {c} IS NOT NULL AND NOT regexp_matches(CAST({c} AS VARCHAR), "
            f"{qlit(check['pattern'])})").fetchall()[0][0]
    elif kind == "no_pii":
        c = qident(check["column"])
        email, phone = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE regexp_matches(CAST({c} AS VARCHAR), {qlit(EMAIL_IN_TEXT)})), "
            f"COUNT(*) FILTER (WHERE regexp_matches(CAST({c} AS VARCHAR), {qlit(PHONE_IN_TEXT)})) FROM {view} "
            f"WHERE {c} IS NOT NULL").fetchall()[0]
        failing = con.execute(
            f"SELECT COUNT(*) FROM {view} WHERE {c} IS NOT NULL AND (regexp_matches(CAST({c} AS VARCHAR), "
            f"{qlit(EMAIL_IN_TEXT)}) OR regexp_matches(CAST({c} AS VARCHAR), {qlit(PHONE_IN_TEXT)}))").fetchall()[0][0]
        details = {"rows_with_email": int(email), "rows_with_phone": int(phone)}
    else:  # pragma: no cover
        raise ValueError(kind)

    failing = int(failing)
    failing_pct = failing / total if total else 0.0
    passed = failing_pct <= (1 - mostly) + 1e-12
    return {**base, "column": check.get("column") or check.get("columns"), "passed": passed, "failing": failing,
            "failing_pct": round(failing_pct, 4), **({"details": details} if details else {})}
