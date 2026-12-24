"""Operational source: a private Postgres cluster owned by this project.

By default the project runs its own cluster from the local Postgres binaries
(``initdb``/``pg_ctl``) under ``.blindfold/postgres`` on 127.0.0.1:<pg_port>, so it
never touches any other Postgres server on the machine. Set ``pg_dsn`` (or
``BLINDFOLD_PG_DSN``) to use an external server instead, e.g. the one in
``docker-compose.yml``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import psycopg
import pyarrow as pa

from ..util import normalize_arrow

SHOP_DB = "shop"
PG_USER = "blindfold"

_PG_TYPES = {
    "bigint": "bigint", "int8": "bigint", "integer": "int", "int4": "int", "smallint": "int",
    "numeric": "double", "double precision": "double", "real": "double",
    "text": "string", "character varying": "string", "character": "string", "uuid": "string",
    "boolean": "boolean", "date": "date",
    "timestamp with time zone": "timestamp", "timestamp without time zone": "timestamp",
}


# Arrow types for common Postgres type OIDs, so all-NULL columns keep their real type.
_OID_ARROW = {
    20: pa.int64(), 21: pa.int32(), 23: pa.int32(), 1700: pa.float64(), 700: pa.float64(), 701: pa.float64(),
    25: pa.string(), 1043: pa.string(), 1042: pa.string(), 2950: pa.string(), 16: pa.bool_(),
    1082: pa.date32(), 1114: pa.timestamp("us"), 1184: pa.timestamp("us", tz="UTC"),
}


class PostgresCluster:
    def __init__(self, data_dir: Path, port: int, log_path: Path, dsn: str | None = None):
        self.data_dir = Path(data_dir)
        self.port = port
        self.log_path = Path(log_path)
        self.external_dsn = dsn

    # A clean C locale avoids "postmaster became multithreaded during startup" on macOS.
    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        env.setdefault("LC_ALL", "en_US.UTF-8")
        env.setdefault("LANG", "en_US.UTF-8")
        return env

    @staticmethod
    def binaries_available() -> bool:
        return bool(shutil.which("initdb") and shutil.which("pg_ctl"))

    @property
    def managed(self) -> bool:
        return self.external_dsn is None

    def dsn(self, dbname: str = SHOP_DB) -> str:
        if self.external_dsn:
            # Swap the database name in a libpq keyword DSN or URL.
            base = self.external_dsn
            if base.startswith("postgres"):
                head, _, _ = base.rpartition("/")
                return f"{head}/{dbname}"
            parts = [p for p in base.split() if not p.startswith("dbname=")]
            return " ".join(parts + [f"dbname={dbname}"])
        return f"host=127.0.0.1 port={self.port} user={PG_USER} dbname={dbname} connect_timeout=5"

    def is_running(self) -> bool:
        try:
            with psycopg.connect(self.dsn("postgres"), connect_timeout=2):
                return True
        except psycopg.Error:
            return False

    def start(self) -> None:
        if not self.managed:
            if not self.is_running():
                raise RuntimeError("external Postgres (pg_dsn) is not reachable")
            return
        if self.is_running():
            return
        if not self.binaries_available():
            raise RuntimeError(
                "Postgres binaries (initdb, pg_ctl) not found. Install them (macOS: `brew install postgresql@17`) "
                "or point BLINDFOLD_PG_DSN at a running server (see docker-compose.yml)."
            )
        if not (self.data_dir / "PG_VERSION").exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["initdb", "-D", str(self.data_dir), "-U", PG_USER, "--auth=trust", "-E", "UTF8", "--no-locale"],
                check=True, capture_output=True, env=self._env(),
            )
        opts = f"-p {self.port} -c listen_addresses=127.0.0.1 -c unix_socket_directories=''"
        subprocess.run(
            ["pg_ctl", "-D", str(self.data_dir), "-l", str(self.log_path), "-o", opts, "-w", "-t", "30", "start"],
            check=True, capture_output=True, env=self._env(),
        )

    def stop(self) -> None:
        if not self.managed or not (self.data_dir / "postmaster.pid").exists():
            return
        subprocess.run(["pg_ctl", "-D", str(self.data_dir), "-m", "fast", "-w", "stop"],
                       check=False, capture_output=True, env=self._env())

    def ensure_database(self, name: str = SHOP_DB) -> None:
        with psycopg.connect(self.dsn("postgres"), autocommit=True) as conn:
            exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
            if not exists:
                conn.execute(f'CREATE DATABASE "{name}"')


class PostgresDB:
    """Query helpers for the shop database."""

    def __init__(self, cluster: PostgresCluster, dbname: str = SHOP_DB):
        self.cluster = cluster
        self.dbname = dbname

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.cluster.dsn(self.dbname)) as conn:
            yield conn

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self.connect() as conn:
            conn.execute(sql, params)

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            return
        with self.connect() as conn, conn.cursor() as cur:
            cur.executemany(sql, rows)

    def query(self, sql: str, params: Sequence[Any] | None = None) -> list[tuple]:
        with self.connect() as conn:
            return conn.execute(sql, params).fetchall()

    def scalar(self, sql: str, params: Sequence[Any] | None = None) -> Any:
        rows = self.query(sql, params)
        return rows[0][0] if rows else None

    def query_arrow(self, sql: str, params: Sequence[Any] | None = None) -> pa.Table:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            names = [d.name for d in cur.description]
            oids = [d.type_code for d in cur.description]
            rows = cur.fetchall()
        columns = list(zip(*rows)) if rows else [[] for _ in names]
        arrays = []
        for oid, col in zip(oids, columns):
            values = list(col)
            arrow_type = _OID_ARROW.get(oid)
            if oid == 1700:  # numeric -> float64
                values = [None if v is None else float(v) for v in values]
            try:
                arrays.append(pa.array(values, type=arrow_type))
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                arrays.append(pa.array([None if v is None else str(v) for v in values], type=pa.string()))
        return normalize_arrow(pa.table(arrays, names=names))

    def table_exists(self, table: str, schema: str = "public") -> bool:
        return bool(self.scalar(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = %s AND table_name = %s", (schema, table)))

    def columns(self, table: str, schema: str = "public") -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position", (schema, table))
        return [{"name": r[0], "type": _PG_TYPES.get(r[1], "string"), "nullable": r[2] == "YES"} for r in rows]
