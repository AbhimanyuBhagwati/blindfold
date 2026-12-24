"""Snowflake, locally: fakesnow runs the real ``snowflake-connector-python`` API on DuckDB files.

Each Snowflake database is a file in ``.blindfold/snowflake/<DB>.db``. fakesnow attaches
the database named at connect time, so this adapter opens one short-lived
connection per database and closes it right away (DuckDB files are single-writer).

Two databases are used:
  * ``CRM``       - a source owned by "marketing" (``CRM.MARKETING.CAMPAIGN_TOUCHES``)
  * ``ANALYTICS`` - the gold serving layer (``ANALYTICS.MARTS.*``) written by the pipeline
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import fakesnow
import pyarrow as pa
import snowflake.connector
import snowflake.connector.pandas_tools as sf_pandas_tools

from ..util import ARROW_TYPE, logical_from_arrow, normalize_arrow

_SF_TYPES = {
    "string": "VARCHAR",
    "bigint": "NUMBER(38,0)",
    "int": "NUMBER(38,0)",
    "double": "FLOAT",
    "boolean": "BOOLEAN",
    "date": "DATE",
    "timestamp": "TIMESTAMP_NTZ",
}


def logical_from_snowflake(sf_type: str) -> str:
    t = sf_type.upper()
    if t.startswith("NUMBER"):
        inner = t[t.find("(") + 1:t.find(")")] if "(" in t else "38,0"
        scale = int(inner.split(",")[1]) if "," in inner else 0
        return "bigint" if scale == 0 else "double"
    if t.startswith(("FLOAT", "DOUBLE", "REAL", "DECIMAL")):
        return "double"
    if t.startswith(("VARCHAR", "TEXT", "STRING", "CHAR")):
        return "string"
    if t.startswith("TIMESTAMP"):
        return "timestamp"
    if t.startswith("DATE"):
        return "date"
    if t.startswith("BOOLEAN"):
        return "boolean"
    return "string"


class SnowflakeLocal:
    # Note: write_pandas is looked up on the module at call time so fakesnow's patch applies.

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self, database: str, schema: str | None = None) -> Iterator[Any]:
        """Open one connection. fakesnow patches the connector globally, so never nest these."""
        patcher, conn = None, None
        for attempt in range(6):  # another process may briefly hold the DuckDB file
            patcher = fakesnow.patch(db_path=str(self.data_dir))
            patcher.__enter__()
            try:
                conn = snowflake.connector.connect(database=database, schema=schema)
                break
            except Exception as exc:  # noqa: BLE001 - lock errors surface as several types
                patcher.__exit__(None, None, None)
                if "lock" not in str(exc).lower() or attempt == 5:
                    raise
                time.sleep(0.5 * (attempt + 1))
        try:
            yield conn
        finally:
            try:
                conn.close()
            finally:
                patcher.__exit__(None, None, None)

    # ---- statements -------------------------------------------------------------
    def execute(self, database: str, sql: str, params: Sequence[Any] | None = None) -> list[tuple]:
        with self.connect(database) as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            try:
                return cur.fetchall()
            except Exception:  # noqa: BLE001 - DDL has no result set
                return []

    def execute_many(self, database: str, statements: Sequence[str]) -> None:
        with self.connect(database) as conn:
            cur = conn.cursor()
            for sql in statements:
                cur.execute(sql)

    def scalar(self, database: str, sql: str, params: Sequence[Any] | None = None) -> Any:
        rows = self.execute(database, sql, params)
        return rows[0][0] if rows else None

    def query_arrow(self, database: str, sql: str, params: Sequence[Any] | None = None) -> pa.Table:
        with self.connect(database) as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            if hasattr(cur, "fetch_arrow_all"):  # real Snowflake
                table = cur.fetch_arrow_all() or pa.table({})
            else:  # fakesnow
                df = cur.fetch_pandas_all()
                table = pa.Table.from_pandas(df, preserve_index=False)
        return normalize_arrow(table)

    # ---- metadata -------------------------------------------------------------------
    def table_exists(self, database: str, schema: str, table: str) -> bool:
        rows = self.execute(
            database,
            f"SELECT COUNT(*) FROM {database}.INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA = '{schema.upper()}' "
            f"AND TABLE_NAME = '{table.upper()}'",
        )
        return bool(rows and rows[0][0])

    def columns(self, database: str, schema: str, table: str) -> list[dict[str, Any]]:
        rows = self.execute(database, f"DESCRIBE TABLE {database}.{schema}.{table}")
        return [{"name": r[0].lower(), "type": logical_from_snowflake(r[1]), "nullable": True} for r in rows]

    # ---- writes -------------------------------------------------------------------------
    def replace_table(self, database: str, schema: str, table: str, data: pa.Table, comment: str | None = None) -> int:
        """CREATE OR REPLACE a typed table and load `data` into it."""
        cols = ", ".join(f'{f.name.upper()} {_SF_TYPES[logical_from_arrow(f.type)]}' for f in data.schema)
        fq = f"{database}.{schema}.{table}"
        with self.connect(database, schema) as conn:
            cur = conn.cursor()
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {database}.{schema}")
            cur.execute(f"CREATE OR REPLACE TABLE {fq} ({cols})")
            if comment:
                cur.execute(f"COMMENT ON TABLE {fq} IS '{comment.replace(chr(39), '')}'")
            if data.num_rows:
                df = data.rename_columns([c.upper() for c in data.column_names]).to_pandas()
                sf_pandas_tools.write_pandas(conn, df, table.upper(), database=database, schema=schema,
                             auto_create_table=False, overwrite=False, quote_identifiers=False)
        return data.num_rows

    def append_rows(self, database: str, schema: str, table: str, data: pa.Table) -> int:
        if not data.num_rows:
            return 0
        with self.connect(database, schema) as conn:
            df = data.rename_columns([c.upper() for c in data.column_names]).to_pandas()
            sf_pandas_tools.write_pandas(conn, df, table.upper(), database=database, schema=schema,
                         auto_create_table=False, overwrite=False, quote_identifiers=False)
        return data.num_rows

    def clone_table(self, database: str, schema: str, source: str, target: str) -> None:
        self.execute(database, f"CREATE OR REPLACE TABLE {database}.{schema}.{target} CLONE {database}.{schema}.{source}")

    def row_count(self, database: str, schema: str, table: str) -> int:
        return int(self.scalar(database, f"SELECT COUNT(*) FROM {database}.{schema}.{table}") or 0)


def empty_table_for(columns: list[dict[str, str]]) -> pa.Table:
    return pa.table({c["name"]: pa.array([], type=ARROW_TYPE[c["type"]]) for c in columns})
