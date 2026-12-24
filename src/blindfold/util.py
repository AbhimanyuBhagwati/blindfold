"""Small shared helpers: JSON, ids, time, SQL quoting, logical types."""

from __future__ import annotations

import datetime as dt
import decimal
import json
import math
import secrets
from typing import Any

import pyarrow as pa


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def now_iso() -> str:
    return utcnow().isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    return f"{prefix}-{stamp}-{secrets.token_hex(2)}"


def jsonable(value: Any) -> Any:
    """Convert values from Arrow/DuckDB/Postgres into JSON-friendly Python values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 6)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        return jsonable(value.item())
    return str(value)


def dumps(obj: Any, indent: int | None = None) -> str:
    """Deterministic JSON (sorted keys) so prompts and audit rows are stable."""
    return json.dumps(jsonable(obj), sort_keys=True, indent=indent, ensure_ascii=False)


def loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    return json.loads(text)


def qident(name: str) -> str:
    """Quote an identifier for DuckDB/Postgres SQL."""
    return '"' + str(name).replace('"', '""') + '"'


def qlit(value: Any) -> str:
    """Render a Python scalar as a SQL literal (DuckDB dialect)."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float, decimal.Decimal)) and not isinstance(value, bool):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ValueError("non-finite numbers are not allowed in rules")
        return repr(float(value)) if isinstance(value, float) else str(value)
    return "'" + str(value).replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# Logical types: every platform's physical types map onto this small set, which
# is what contracts, drift detection and the agents talk about.
# ---------------------------------------------------------------------------

LOGICAL_TYPES = ("string", "bigint", "int", "double", "boolean", "date", "timestamp")

DUCKDB_TYPE = {
    "string": "VARCHAR",
    "bigint": "BIGINT",
    "int": "INTEGER",
    "double": "DOUBLE",
    "boolean": "BOOLEAN",
    "date": "DATE",
    "timestamp": "TIMESTAMP",
}

ARROW_TYPE = {
    "string": pa.string(),
    "bigint": pa.int64(),
    "int": pa.int32(),
    "double": pa.float64(),
    "boolean": pa.bool_(),
    "date": pa.date32(),
    "timestamp": pa.timestamp("us"),
}

# Type changes that never lose information.
WIDENINGS = {
    ("int", "bigint"),
    ("int", "double"),
    ("bigint", "double"),
    ("date", "timestamp"),
    ("int", "string"),
    ("bigint", "string"),
    ("double", "string"),
    ("boolean", "string"),
    ("date", "string"),
    ("timestamp", "string"),
}


def logical_from_arrow(t: pa.DataType) -> str:
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t):
        return "string"
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_int64(t) or pa.types.is_uint64(t) or pa.types.is_uint32(t):
        return "bigint"
    if pa.types.is_integer(t):
        return "int"
    if pa.types.is_floating(t) or pa.types.is_decimal(t):
        return "double"
    if pa.types.is_timestamp(t):
        return "timestamp"
    if pa.types.is_date(t):
        return "date"
    if pa.types.is_null(t):
        return "string"
    return "string"


def arrow_schema_to_logical(schema: pa.Schema) -> list[dict[str, str]]:
    return [{"name": f.name, "type": logical_from_arrow(f.type)} for f in schema]


def normalize_arrow(table: pa.Table) -> pa.Table:
    """Lower-case column names, decimals -> float64, tz-aware timestamps -> naive UTC (us)."""
    arrays, names = [], []
    for name, col in zip(table.column_names, table.columns):
        t = col.type
        if pa.types.is_decimal(t):
            col = col.cast(pa.float64())
        elif pa.types.is_timestamp(t):
            if t.tz is not None:
                col = col.cast(pa.timestamp("us", tz="UTC")).cast(pa.timestamp("us"))
            elif t.unit != "us":
                col = col.cast(pa.timestamp("us"))
        elif pa.types.is_large_string(t) or pa.types.is_string_view(t):
            col = col.cast(pa.string())
        elif pa.types.is_null(t):
            col = col.cast(pa.string())
        elif pa.types.is_dictionary(t):
            col = col.cast(t.value_type)
        arrays.append(col)
        names.append(str(name).lower())
    return pa.table(arrays, names=names)
