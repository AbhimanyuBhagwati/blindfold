"""Privacy-preserving profiles: what an agent is allowed to know about data.

A profile describes shape, never records:
  * every column: logical type, null %, distinct count
  * numbers and timestamps (non-PII): min / max / mean / median
  * text: length range and *pattern classes* (share of values that look like an
    email, a phone number, an ISO date, a day-first slash date, an integer ...)
  * low-cardinality categorical text (non-PII, not date/number/identifier-like): the
    value domain with counts (<= 20 values)
  * PII-tagged or PII-suspected columns: patterns and lengths only

That is enough to diagnose "dates switched to DD/MM/YYYY", "status values
changed case" or "phone numbers are leaking into notes" without seeing a row.
"""

from __future__ import annotations

from typing import Any

import duckdb

from .transforms import EMAIL_IN_TEXT, PHONE_IN_TEXT
from .util import jsonable, qident, qlit

MAX_DOMAIN = 20

PATTERNS: dict[str, str] = {
    "email": r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$",
    "phone": r"^\+?[0-9][0-9 ().-]{6,}[0-9]$",
    "iso_date": r"^\d{4}-\d{2}-\d{2}$",
    "iso_timestamp": r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?",
    "slash_date": r"^\d{1,2}/\d{1,2}/\d{4}",
    "integer": r"^-?\d+$",
    "decimal": r"^-?\d+\.\d+$",
    "currency_amount": r"^[$€£]\s?-?\d+(\.\d+)?$",
    "uuid": r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
    "url": r"^https?://",
    "blank": r"^\s*$",
}
EMBEDDED = {"contains_email": EMAIL_IN_TEXT, "contains_phone": PHONE_IN_TEXT}
# Text whose values are dates, numbers or identifiers is not categorical: listing its values would leak
# records (a timestamp, an amount, an id) without helping a diagnosis that patterns and ranges cannot make.
VALUE_LIKE = ("email", "phone", "iso_date", "iso_timestamp", "slash_date", "integer", "decimal",
              "currency_amount", "uuid", "url")

_NUMERIC = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "DOUBLE", "FLOAT", "REAL", "DECIMAL")


def _logical(duck_type: str) -> str:
    t = duck_type.upper()
    if t.startswith(("BIGINT", "HUGEINT", "UBIGINT")):
        return "bigint"
    if t.startswith(("INTEGER", "SMALLINT", "TINYINT", "UINTEGER")):
        return "int"
    if t.startswith(("DOUBLE", "FLOAT", "REAL", "DECIMAL")):
        return "double"
    if t.startswith("TIMESTAMP"):
        return "timestamp"
    if t == "DATE":
        return "date"
    if t == "BOOLEAN":
        return "boolean"
    return "string"


def profile_view(con: duckdb.DuckDBPyConnection, view: str, pii: set[str], tags: dict[str, list[str]] | None = None,
                 columns: list[str] | None = None) -> dict[str, Any]:
    tags = tags or {}
    described = [(r[0], r[1]) for r in con.execute(f"DESCRIBE {view}").fetchall()]
    total = int(con.execute(f"SELECT COUNT(*) FROM {view}").fetchall()[0][0])
    wanted = set(columns) if columns else None
    out: dict[str, Any] = {"rows": total, "columns": {}}
    for name, duck_type in described:
        if wanted is not None and name not in wanted:
            continue
        if name.startswith("_") and wanted is None:
            continue  # pipeline metadata columns
        out["columns"][name] = _profile_column(con, view, name, duck_type, total, name in pii, tags.get(name, []))
    if wanted:
        unknown = sorted(wanted - {n for n, _ in described})
        if unknown:
            out["unknown_columns"] = unknown
    return out


def _profile_column(con, view: str, name: str, duck_type: str, total: int, is_pii: bool,
                    tags: list[str]) -> dict[str, Any]:
    c = qident(name)
    logical = _logical(duck_type)
    nulls, distinct = con.execute(f"SELECT COUNT(*) FILTER (WHERE {c} IS NULL), COUNT(DISTINCT {c}) FROM {view}").fetchall()[0]
    col: dict[str, Any] = {
        "type": logical,
        "null_pct": round(nulls / total, 4) if total else 0.0,
        "distinct": int(distinct),
    }
    if tags:
        col["tags"] = tags
    if is_pii:
        col["pii"] = True
    non_null = total - nulls
    if non_null == 0:
        return col

    if logical in ("bigint", "int", "double"):
        if not is_pii:
            lo, hi, mean, med, neg, zero = con.execute(
                f"SELECT MIN({c}), MAX({c}), AVG({c}), MEDIAN({c}), COUNT(*) FILTER (WHERE {c} < 0), "
                f"COUNT(*) FILTER (WHERE {c} = 0) FROM {view}").fetchall()[0]
            col.update(min=jsonable(lo), max=jsonable(hi), mean=jsonable(mean), median=jsonable(med),
                       negatives=int(neg), zeros=int(zero))
        return col
    if logical in ("timestamp", "date"):
        if not is_pii:
            lo, hi = con.execute(f"SELECT MIN({c}), MAX({c}) FROM {view}").fetchall()[0]
            col.update(min=jsonable(lo), max=jsonable(hi))
        return col
    if logical == "boolean":
        t = con.execute(f"SELECT COUNT(*) FILTER (WHERE {c}) FROM {view}").fetchall()[0][0]
        col["true_pct"] = round(t / non_null, 4)
        return col

    # text
    s = f"CAST({c} AS VARCHAR)"
    lmin, lmax, lavg = con.execute(f"SELECT MIN(length({s})), MAX(length({s})), AVG(length({s})) FROM {view} "
                                   f"WHERE {c} IS NOT NULL").fetchall()[0]
    col["length"] = {"min": int(lmin), "max": int(lmax), "avg": round(float(lavg), 1)}
    selects = [f"COUNT(*) FILTER (WHERE regexp_matches({s}, {qlit(p)}))" for p in PATTERNS.values()]
    selects += [f"COUNT(*) FILTER (WHERE regexp_matches({s}, {qlit(p)}))" for p in EMBEDDED.values()]
    counts = con.execute(f"SELECT {', '.join(selects)} FROM {view} WHERE {c} IS NOT NULL").fetchall()[0]
    names = list(PATTERNS) + list(EMBEDDED)
    patterns = {n: round(v / non_null, 4) for n, v in zip(names, counts) if v}
    col["patterns"] = patterns
    if patterns.get("slash_date"):
        # Which part of D/M/Y could be a day? Evidence, not values.
        day_first, month_first = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE TRY_CAST(split_part({s}, '/', 1) AS INT) > 12), "
            f"COUNT(*) FILTER (WHERE TRY_CAST(split_part(split_part({s}, '/', 2), ' ', 1) AS INT) > 12) "
            f"FROM {view} WHERE regexp_matches({s}, {qlit(PATTERNS['slash_date'])})").fetchall()[0]
        col["slash_date_evidence"] = {"first_part_gt_12": int(day_first), "second_part_gt_12": int(month_first),
                                      "has_time": bool(con.execute(
                                          f"SELECT COUNT(*) FILTER (WHERE regexp_matches({s}, "
                                          f"'^\\d{{1,2}}/\\d{{1,2}}/\\d{{4}} \\d{{1,2}}:\\d{{2}}')) FROM {view}"
                                      ).fetchall()[0][0])}
        if not is_pii:
            # When neither part exceeds 12 the counts cannot decide; the date range each reading would
            # produce usually can (compare it with the clock or with the dates already in silver).
            d = f"split_part(trim({s}), ' ', 1)"
            parts = []
            for fmt in ("%d/%m/%Y", "%m/%d/%Y"):
                parts += [f"MIN(TRY_STRPTIME({d}, '{fmt}'))", f"MAX(TRY_STRPTIME({d}, '{fmt}'))",
                          f"COUNT(*) FILTER (WHERE TRY_STRPTIME({d}, '{fmt}') IS NULL)"]
            r = con.execute(f"SELECT {', '.join(parts)} FROM {view} "
                            f"WHERE regexp_matches({s}, {qlit(PATTERNS['slash_date'])})").fetchall()[0]
            ev = col["slash_date_evidence"]
            ev["read_day_first"] = {"min": jsonable(r[0]), "max": jsonable(r[1]), "unparseable": int(r[2])}
            ev["read_month_first"] = {"min": jsonable(r[3]), "max": jsonable(r[4]), "unparseable": int(r[5])}
    suspected = (patterns.get("contains_email", 0) + patterns.get("contains_phone", 0)) > 0.02
    if suspected and not is_pii:
        col["pii_suspected"] = True
    value_like = sum(patterns.get(p, 0) for p in VALUE_LIKE) > 0.5
    if not is_pii and not suspected and value_like:
        col["domain_withheld"] = "values look like dates, numbers or identifiers"
    elif not is_pii and not suspected and distinct <= MAX_DOMAIN:
        rows = con.execute(f"SELECT {s}, COUNT(*) FROM {view} WHERE {c} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").fetchall()
        col["domain"] = {r[0]: int(r[1]) for r in rows}
    return col
