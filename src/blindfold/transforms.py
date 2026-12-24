"""The transform rule library: how bronze rows become silver rows.

Agents never write SQL. They compose rules from this fixed library, with
parameters that are validated against the batch's columns, and the engine
compiles them into DuckDB SQL. Predicates use a small structured grammar,
identifiers are always quoted and literals always escaped, so a rule cannot
smuggle arbitrary SQL in (or data out).

Rules run in order. Rules with ``on_error: "quarantine"`` and ``quarantine_if``
divert rows into a quarantine set (with the rule id as the reason) instead of
dropping them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import duckdb

from .util import DUCKDB_TYPE, LOGICAL_TYPES, qident, qlit

EMAIL_IN_TEXT = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
# International (+44 20 7946 0958), North American ((415) 555-0100) and national trunk (020 7946 0958)
# numbers. Shared by the guard, mask_pii, the no_pii check and profiling, in Python re and DuckDB RE2 alike;
# tests pin both what it catches and the metadata it must leave alone (timestamps, amounts, batch ids).
PHONE_IN_TEXT = (r"(?:\+\d{1,3}[\s.-]?\(?\d{1,4}\)?(?:[\s.-]?\d{2,4}){2,4})"
                 r"|(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4})"
                 r"|(?:\b0\d{2,4}[\s.-]\d{3,4}[\s.-]?\d{3,4}\b)")

RULE_DOCS: dict[str, str] = {
    "trim": "Strip surrounding whitespace. Params: column.",
    "lowercase": "Lower-case a text column. Params: column.",
    "uppercase": "Upper-case a text column. Params: column.",
    "map_values": "Replace values via a mapping, e.g. {'PAID': 'paid'}. Params: column, mapping, "
                  "case_insensitive (default true; keys are compared trimmed and lower-cased).",
    "cast": "Cast to a logical type (string|bigint|int|double|boolean|date|timestamp). Params: column, to, "
            "on_error ('null' or 'quarantine', default 'quarantine').",
    "parse_timestamp": "Parse text into a timestamp trying strptime formats in order, e.g. ['%Y-%m-%d', "
                       "'%d/%m/%Y %H:%M']. Params: column, formats, on_error ('null' or 'quarantine').",
    "scale": "Multiply a numeric column by factor, optionally only where a predicate holds (e.g. cents -> "
             "dollars: factor 0.01). Params: column, factor, when (optional predicate).",
    "fill_null": "Replace NULLs with a constant. Params: column, value.",
    "hash_column": "Add/replace column `target` with sha256(lower(trim(column))) for privacy-safe joins. "
                   "Params: column, target.",
    "mask_pii": "Mask a PII or free-text column. method 'redact' replaces embedded emails/phone numbers with "
                "<email>/<phone>; 'hash' replaces the value with its sha256; 'drop' removes the column. "
                "Params: column, method.",
    "regex_replace": "Regex replace (RE2 syntax) on a text column. Params: column, pattern, replacement.",
    "quarantine_if": "Divert rows matching a predicate to quarantine. Params: when (predicate), label (optional).",
    "dedupe": "Keep one row per key, the newest by order_by. Params: keys (list), order_by, "
              "descending (default true).",
}

PREDICATE_DOC = (
    "Predicate grammar: {column, op, value?, value2?} where op is one of is_null, not_null, eq, ne, lt, le, gt, "
    "ge, in, not_in (value is a list), matches, not_matches (value is an RE2 regex), between (value..value2); "
    "combine with {all: [...]} or {any: [...]}."
)

_CMP = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class RuleError(ValueError):
    """A rule that cannot be applied; the message is shown to the agent verbatim."""


@dataclass
class TransformResult:
    clean_view: str
    quarantine_view: str | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0
    rows_quarantined: int = 0
    duplicates_removed: int = 0

    @property
    def quarantine_rate(self) -> float:
        return self.rows_quarantined / self.rows_in if self.rows_in else 0.0

    def summary(self) -> dict[str, Any]:
        reasons: dict[str, int] = {}
        for s in self.steps:
            if s.get("quarantined"):
                reasons[s["rule_id"]] = reasons.get(s["rule_id"], 0) + s["quarantined"]
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_quarantined": self.rows_quarantined,
            "quarantine_rate": round(self.quarantine_rate, 4),
            "duplicates_removed": self.duplicates_removed,
            "quarantine_by_rule": reasons,
            "steps": self.steps,
        }


# ---------------------------------------------------------------------------
# predicates
# ---------------------------------------------------------------------------

def compile_predicate(pred: Any, columns: dict[str, str], depth: int = 0) -> str:
    if not isinstance(pred, dict):
        raise RuleError(f"predicate must be an object. {PREDICATE_DOC}")
    if depth > 3:
        raise RuleError("predicate nesting is limited to 3 levels")
    if "all" in pred or "any" in pred:
        key = "all" if "all" in pred else "any"
        parts = pred[key]
        if not isinstance(parts, list) or not parts:
            raise RuleError(f"'{key}' needs a non-empty list of predicates")
        joiner = " AND " if key == "all" else " OR "
        return "(" + joiner.join(compile_predicate(p, columns, depth + 1) for p in parts) + ")"
    col, op = pred.get("column"), pred.get("op")
    if col not in columns:
        raise RuleError(f"predicate column {col!r} does not exist here; columns: {sorted(columns)}")
    c = qident(col)
    if op == "is_null":
        return f"({c} IS NULL)"
    if op == "not_null":
        return f"({c} IS NOT NULL)"
    if op in _CMP:
        if "value" not in pred:
            raise RuleError(f"op {op!r} needs 'value'")
        return f"({c} {_CMP[op]} {qlit(pred['value'])})"
    if op in ("in", "not_in"):
        values = pred.get("value")
        if not isinstance(values, list) or not values:
            raise RuleError(f"op {op!r} needs 'value' as a non-empty list")
        inner = ", ".join(qlit(v) for v in values)
        return f"({c} {'NOT IN' if op == 'not_in' else 'IN'} ({inner}))"
    if op in ("matches", "not_matches"):
        pattern = pred.get("value")
        if not isinstance(pattern, str):
            raise RuleError(f"op {op!r} needs 'value' as a regex string")
        expr = f"regexp_matches(CAST({c} AS VARCHAR), {qlit(pattern)})"
        return f"({expr})" if op == "matches" else f"(NOT {expr})"
    if op == "between":
        if "value" not in pred or "value2" not in pred:
            raise RuleError("op 'between' needs 'value' and 'value2'")
        return f"({c} BETWEEN {qlit(pred['value'])} AND {qlit(pred['value2'])})"
    raise RuleError(f"unknown predicate op {op!r}. {PREDICATE_DOC}")


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _need(rule: dict, *keys: str) -> None:
    missing = [k for k in keys if rule.get(k) in (None, "", [])]
    if missing:
        raise RuleError(f"rule {rule.get('type')!r} is missing {missing}. {RULE_DOCS.get(rule.get('type'), '')}")


def _need_column(rule: dict, columns: dict[str, str], key: str = "column") -> str:
    col = rule.get(key)
    if col not in columns:
        raise RuleError(f"{key} {col!r} does not exist at this point in the spec; columns: {sorted(columns)}")
    return col


def validate_rule_shape(rule: dict[str, Any]) -> None:
    """Checks that do not depend on the data's columns."""
    kind = rule.get("type")
    if kind not in RULE_DOCS:
        raise RuleError(f"unknown rule type {kind!r}; available: {sorted(RULE_DOCS)}")
    if kind in ("trim", "lowercase", "uppercase", "fill_null", "mask_pii", "regex_replace", "scale",
                "map_values", "cast", "parse_timestamp", "hash_column"):
        _need(rule, "column")
    if kind == "map_values":
        mapping = rule.get("mapping")
        if not isinstance(mapping, dict) or not mapping:
            raise RuleError("map_values needs 'mapping' as a non-empty object of from -> to")
    if kind == "cast":
        if rule.get("to") not in LOGICAL_TYPES:
            raise RuleError(f"cast 'to' must be one of {LOGICAL_TYPES}")
    if kind in ("cast", "parse_timestamp") and rule.get("on_error", "quarantine") not in ("null", "quarantine"):
        raise RuleError("on_error must be 'null' or 'quarantine'")
    if kind == "parse_timestamp":
        formats = rule.get("formats")
        if not isinstance(formats, list) or not formats or not all(isinstance(f, str) and "%" in f for f in formats):
            raise RuleError("parse_timestamp needs 'formats': a list of strptime formats such as '%d/%m/%Y'")
    if kind == "scale":
        if not isinstance(rule.get("factor"), (int, float)) or isinstance(rule.get("factor"), bool):
            raise RuleError("scale needs a numeric 'factor'")
    if kind == "fill_null" and "value" not in rule:
        raise RuleError("fill_null needs 'value'")
    if kind == "hash_column":
        _need(rule, "target")
        if not _IDENT.match(str(rule["target"])):
            raise RuleError("hash_column 'target' must be a snake_case identifier")
    if kind == "mask_pii" and rule.get("method") not in ("redact", "hash", "drop"):
        raise RuleError("mask_pii 'method' must be 'redact', 'hash' or 'drop'")
    if kind == "regex_replace":
        _need(rule, "pattern")
        if "replacement" not in rule:
            raise RuleError("regex_replace needs 'replacement'")
    if kind == "quarantine_if" and not isinstance(rule.get("when"), dict):
        raise RuleError(f"quarantine_if needs 'when'. {PREDICATE_DOC}")
    if kind == "dedupe":
        keys = rule.get("keys")
        if not isinstance(keys, list) or not keys:
            raise RuleError("dedupe needs 'keys' as a non-empty list")
        _need(rule, "order_by")


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------

def _columns_of(con: duckdb.DuckDBPyConnection, view: str) -> dict[str, str]:
    return {r[0]: r[1] for r in con.execute(f"DESCRIBE {view}").fetchall()}


def _count(con: duckdb.DuckDBPyConnection, view: str) -> int:
    return int(con.execute(f"SELECT COUNT(*) FROM {view}").fetchall()[0][0])


def _as_text_select(view: str, columns: dict[str, str], reason: str) -> str:
    cols = ", ".join(f"CAST({qident(c)} AS VARCHAR) AS {qident(c)}" for c in columns)
    return f"SELECT {cols}, {qlit(reason)} AS _quarantine_reason FROM {view}"


def apply_rules(con: duckdb.DuckDBPyConnection, source_view: str, rules: list[dict[str, Any]],
                prefix: str = "t") -> TransformResult:
    """Apply `rules` to `source_view`. Creates temp views `<prefix>_clean` and `<prefix>_quarantine`."""
    columns = _columns_of(con, source_view)
    current = source_view
    quarantine_parts: list[str] = []
    steps: list[dict[str, Any]] = []
    rows_in = _count(con, source_view)
    rows_now = rows_in
    duplicates = 0

    for i, rule in enumerate(rules):
        validate_rule_shape(rule)
        kind, rid = rule["type"], rule.get("id") or f"rule_{i + 1}"
        nxt = f"{prefix}_s{i + 1}"
        quarantined = 0
        sql: str

        if kind in ("trim", "lowercase", "uppercase", "regex_replace", "map_values", "fill_null", "scale"):
            col = _need_column(rule, columns)
            c = qident(col)
            if kind == "trim":
                expr = f"trim(CAST({c} AS VARCHAR))"
            elif kind == "lowercase":
                expr = f"lower(CAST({c} AS VARCHAR))"
            elif kind == "uppercase":
                expr = f"upper(CAST({c} AS VARCHAR))"
            elif kind == "regex_replace":
                expr = f"regexp_replace(CAST({c} AS VARCHAR), {qlit(rule['pattern'])}, {qlit(rule['replacement'])}, 'g')"
            elif kind == "map_values":
                ci = rule.get("case_insensitive", True)
                key = f"lower(trim(CAST({c} AS VARCHAR)))" if ci else f"CAST({c} AS VARCHAR)"
                whens = " ".join(
                    f"WHEN {key} = {qlit(str(k).strip().lower() if ci else str(k))} THEN {qlit(v)}"
                    for k, v in rule["mapping"].items()
                )
                expr = f"CASE {whens} ELSE {c} END"
            elif kind == "fill_null":
                expr = f"COALESCE({c}, CAST({qlit(rule['value'])} AS {columns[col]}))"
            else:  # scale
                if not any(t in columns[col].upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")):
                    raise RuleError(f"scale needs a numeric column; {col!r} is {columns[col]}")
                scaled = f"({c} * {qlit(float(rule['factor']))})"
                expr = (f"CASE WHEN COALESCE({compile_predicate(rule['when'], columns)}, FALSE) THEN {scaled} "
                        f"ELSE CAST({c} AS DOUBLE) END") if rule.get("when") else scaled
            sql = f"SELECT * REPLACE ({expr} AS {c}) FROM {current}"

        elif kind in ("cast", "parse_timestamp"):
            col = _need_column(rule, columns)
            c = qident(col)
            if kind == "cast":
                target = DUCKDB_TYPE[rule["to"]]
                converted = f"TRY_CAST({c} AS {target})"
            else:
                target = "TIMESTAMP"
                if columns[col].upper().startswith("TIMESTAMP"):
                    converted = c
                else:
                    parts = [f"TRY_STRPTIME(CAST({c} AS VARCHAR), {qlit(f)})" for f in rule["formats"]]
                    converted = parts[0] if len(parts) == 1 else f"COALESCE({', '.join(parts)})"
            bad = f"({c} IS NOT NULL AND {converted} IS NULL)"
            if rule.get("on_error", "quarantine") == "quarantine":
                quarantine_parts.append(_as_text_select(f"(SELECT * FROM {current} WHERE {bad})", columns, rid))
                sql = f"SELECT * REPLACE ({converted} AS {c}) FROM {current} WHERE NOT {bad}"
            else:
                sql = f"SELECT * REPLACE ({converted} AS {c}) FROM {current}"

        elif kind == "hash_column":
            col = _need_column(rule, columns)
            c, target = qident(col), qident(rule["target"])
            expr = f"CASE WHEN {c} IS NULL THEN NULL ELSE sha256(lower(trim(CAST({c} AS VARCHAR)))) END"
            if rule["target"] in columns:
                sql = f"SELECT * REPLACE ({expr} AS {target}) FROM {current}"
            else:
                sql = f"SELECT *, {expr} AS {target} FROM {current}"

        elif kind == "mask_pii":
            col = _need_column(rule, columns)
            c = qident(col)
            if rule["method"] == "drop":
                if len(columns) == 1:
                    raise RuleError("cannot drop the only column")
                sql = f"SELECT * EXCLUDE ({c}) FROM {current}"
            elif rule["method"] == "hash":
                sql = (f"SELECT * REPLACE (CASE WHEN {c} IS NULL THEN NULL ELSE sha256(CAST({c} AS VARCHAR)) END "
                       f"AS {c}) FROM {current}")
            else:
                redacted = (f"regexp_replace(regexp_replace(CAST({c} AS VARCHAR), {qlit(EMAIL_IN_TEXT)}, "
                            f"'<email>', 'g'), {qlit(PHONE_IN_TEXT)}, '<phone>', 'g')")
                sql = f"SELECT * REPLACE ({redacted} AS {c}) FROM {current}"

        elif kind == "quarantine_if":
            pred = compile_predicate(rule["when"], columns)
            reason = rule.get("label") or rid
            hit = f"COALESCE({pred}, FALSE)"
            quarantine_parts.append(_as_text_select(f"(SELECT * FROM {current} WHERE {hit})", columns, reason))
            sql = f"SELECT * FROM {current} WHERE NOT {hit}"

        elif kind == "dedupe":
            keys = rule["keys"]
            for k in keys + [rule["order_by"]]:
                if k not in columns:
                    raise RuleError(f"dedupe column {k!r} does not exist; columns: {sorted(columns)}")
            direction = "DESC" if rule.get("descending", True) else "ASC"
            sql = (f"SELECT * FROM {current} QUALIFY row_number() OVER (PARTITION BY "
                   f"{', '.join(qident(k) for k in keys)} ORDER BY {qident(rule['order_by'])} {direction} "
                   f"NULLS LAST) = 1")
        else:  # pragma: no cover - validate_rule_shape guards this
            raise RuleError(f"unsupported rule type {kind!r}")

        try:
            con.execute(f"CREATE OR REPLACE TEMP VIEW {nxt} AS {sql}")
            rows_after = _count(con, nxt)
        except duckdb.Error as exc:
            raise RuleError(f"rule {rid!r} ({kind}) failed: {str(exc).splitlines()[0][:300]}") from exc

        removed = rows_now - rows_after
        if kind == "dedupe":
            duplicates += removed
        else:
            quarantined = removed
        steps.append({"rule_id": rid, "type": kind, "rows_in": rows_now, "rows_out": rows_after,
                      **({"quarantined": quarantined} if quarantined else {}),
                      **({"duplicates_removed": removed} if kind == "dedupe" and removed else {})})
        rows_now = rows_after
        current = nxt
        columns = _columns_of(con, current)

    con.execute(f"CREATE OR REPLACE TEMP VIEW {prefix}_clean AS SELECT * FROM {current}")
    q_view = None
    if quarantine_parts:
        q_view = f"{prefix}_quarantine"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {q_view} AS " + " UNION ALL BY NAME ".join(quarantine_parts))
    total_q = sum(s.get("quarantined", 0) for s in steps)
    return TransformResult(clean_view=f"{prefix}_clean", quarantine_view=q_view, steps=steps, rows_in=rows_in,
                           rows_out=rows_now, rows_quarantined=total_q, duplicates_removed=duplicates)


def validate_spec(rules: list[dict[str, Any]], columns: dict[str, str]) -> None:
    """Compile a whole spec against an empty relation with these (DuckDB-typed) columns."""
    con = duckdb.connect()
    try:
        cols = ", ".join(f"CAST(NULL AS {t}) AS {qident(n)}" for n, t in columns.items())
        con.execute(f"CREATE TEMP VIEW v_src AS SELECT {cols} WHERE FALSE")
        apply_rules(con, "v_src", rules, prefix="v")
    finally:
        con.close()


def next_rule_id(rules: list[dict[str, Any]], rule: dict[str, Any]) -> str:
    base = rule["type"] + (f"_{rule['column']}" if rule.get("column") else "")
    base = re.sub(r"[^a-z0-9_]", "_", base.lower())
    existing = {r.get("id") for r in rules}
    if base not in existing:
        return base
    n = 2
    while f"{base}_{n}" in existing:
        n += 1
    return f"{base}_{n}"
