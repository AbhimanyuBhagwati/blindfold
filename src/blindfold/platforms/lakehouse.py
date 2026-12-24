"""Databricks, locally: Delta Lake tables (delta-rs) in a Unity-Catalog-style namespace.

Tables live at ``.blindfold/lakehouse/<schema>/<table>`` and are addressed as
``<schema>.<table>`` (``raw.web_events``, ``bronze.orders``, ``silver.orders`` ...).
This is the same open table format Databricks uses, so you get its real
features: ACID appends, MERGE upserts, schema evolution, time travel, RESTORE,
change data feed and CHECK constraints. SQL over the tables runs on DuckDB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
from deltalake import CommitProperties, DeltaTable, write_deltalake

from ..util import normalize_arrow


class Lakehouse:
    catalog = "lakehouse"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- naming -------------------------------------------------------------------
    def path(self, name: str) -> Path:
        parts = name.split(".")
        if parts[0] == self.catalog:
            parts = parts[1:]
        if len(parts) != 2:
            raise ValueError(f"expected <schema>.<table>, got {name!r}")
        return self.root / parts[0] / parts[1]

    def exists(self, name: str) -> bool:
        return (self.path(name) / "_delta_log").exists()

    def table(self, name: str, version: int | None = None) -> DeltaTable:
        return DeltaTable(str(self.path(name)), version=version)

    def version(self, name: str) -> int | None:
        return self.table(name).version() if self.exists(name) else None

    # ---- reads -----------------------------------------------------------------------
    def dataset(self, name: str, version: int | None = None):
        return self.table(name, version).to_pyarrow_dataset()

    def read(self, name: str, version: int | None = None, where: str | None = None) -> pa.Table:
        """Read a table (optionally at a version, optionally filtered with a DuckDB predicate).

        Rows are materialised and normalised first: delta-rs writes MERGE output as
        string_view, and DuckDB's filter pushdown into a raw pyarrow dataset then
        trips over mixed string/string_view kernels.
        """
        table = normalize_arrow(self.dataset(name, version).to_table())
        if where is None:
            return table
        con = duckdb.connect()
        try:
            con.register("t", table)
            return normalize_arrow(con.sql(f"SELECT * FROM t WHERE {where}").fetch_arrow_table())
        finally:
            con.close()

    def row_count(self, name: str) -> int:
        return self.dataset(name).count_rows() if self.exists(name) else 0

    def columns(self, name: str) -> list[pa.Field]:
        return list(self.dataset(name).schema)

    def read_changes(self, name: str, from_version: int) -> tuple[pa.Table, int]:
        """Rows inserted since `from_version` (exclusive) via Change Data Feed. Returns (rows, latest version)."""
        dt = self.table(name)
        latest = dt.version()
        if latest <= from_version:
            return pa.table({}), latest
        reader = dt.load_cdf(starting_version=from_version + 1, ending_version=latest)
        changes = reader.read_all()
        if not isinstance(changes, pa.Table):
            changes = pa.table(changes)
        changes = normalize_arrow(changes)
        con = duckdb.connect()
        try:
            con.register("c", changes)
            rows = con.sql(
                "SELECT * EXCLUDE (_change_type, _commit_version, _commit_timestamp) FROM c "
                "WHERE _change_type = 'insert'"
            ).fetch_arrow_table()
        finally:
            con.close()
        return normalize_arrow(rows), latest

    def history(self, name: str, limit: int = 10) -> list[dict[str, Any]]:
        out = []
        for h in self.table(name).history(limit):
            metrics = h.get("operationMetrics") or {}
            out.append({
                "version": h.get("version"),
                "timestamp": h.get("timestamp"),
                "operation": h.get("operation"),
                "metrics": {k: v for k, v in metrics.items() if k.startswith(("num_", "num", "rows"))},
                "actor": h.get("blindfold.actor"),
                "note": h.get("blindfold.note"),
            })
        return out

    # ---- writes ------------------------------------------------------------------------
    @staticmethod
    def _commit(actor: str, note: str | None) -> CommitProperties:
        meta = {"blindfold.actor": actor}
        if note:
            meta["blindfold.note"] = note[:300]
        return CommitProperties(custom_metadata=meta)

    def append(self, name: str, data: pa.Table, actor: str = "pipeline", note: str | None = None,
               configuration: dict[str, str] | None = None) -> int:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(path), data, mode="append", schema_mode="merge",
                        configuration=configuration if not self.exists(name) else None,
                        commit_properties=self._commit(actor, note))
        return self.table(name).version()

    def overwrite(self, name: str, data: pa.Table, actor: str = "pipeline", note: str | None = None) -> int:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(path), data, mode="overwrite", schema_mode="overwrite",
                        commit_properties=self._commit(actor, note))
        return self.table(name).version()

    def merge_upsert(self, name: str, data: pa.Table, keys: list[str], order_col: str | None = None,
                     actor: str = "pipeline", note: str | None = None) -> dict[str, Any]:
        """Upsert by key; when `order_col` is given, an incoming row only replaces an older one."""
        if not self.exists(name):
            version = self.append(name, data, actor=actor, note=note)
            return {"inserted": data.num_rows, "updated": 0, "version": version}
        predicate = " AND ".join(f't."{k}" = s."{k}"' for k in keys)
        merger = self.table(name).merge(
            source=data, predicate=predicate, source_alias="s", target_alias="t", merge_schema=True,
            commit_properties=self._commit(actor, note),
        )
        update_when = f's."{order_col}" >= t."{order_col}" OR t."{order_col}" IS NULL' if order_col else None
        metrics = (merger.when_matched_update_all(predicate=update_when) if update_when
                   else merger.when_matched_update_all()).when_not_matched_insert_all().execute()
        return {
            "inserted": metrics.get("num_target_rows_inserted", 0),
            "updated": metrics.get("num_target_rows_updated", 0),
            "version": self.table(name).version(),
        }

    def restore(self, name: str, version: int, actor: str = "pipeline", note: str | None = None) -> int:
        self.table(name).restore(version, commit_properties=self._commit(actor, note))
        return self.table(name).version()
