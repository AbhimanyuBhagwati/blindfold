"""Control plane: a local SQLite database holding everything *about* the data.

Events, batches, versioned pipeline specs (contracts and transform rules),
agent episodes and transcripts, the audit log, approvals, incidents, metrics
and watermarks all live here. No row-level data is stored in this database,
so the dashboard can read it freely.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .util import dumps, loads, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  type TEXT NOT NULL,
  entity TEXT,
  payload TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  created_at TEXT NOT NULL,
  processed_at TEXT,
  handler TEXT,
  episode_id INTEGER,
  parent_id INTEGER,
  note TEXT
);
CREATE INDEX IF NOT EXISTS events_status ON events(status, id);

CREATE TABLE IF NOT EXISTS batches (
  batch_id TEXT PRIMARY KEY,
  entity TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'incremental',
  status TEXT NOT NULL,
  hold_reason TEXT,
  staged_path TEXT,
  row_count INTEGER,
  schema TEXT,
  source_ref TEXT,
  details TEXT NOT NULL DEFAULT '{}',
  bronze_version INTEGER,
  silver_version INTEGER,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS batches_entity ON batches(entity, created_at);

CREATE TABLE IF NOT EXISTS specs (
  entity TEXT NOT NULL,
  kind TEXT NOT NULL,
  version INTEGER NOT NULL,
  body TEXT NOT NULL,
  author TEXT NOT NULL,
  reason TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY (entity, kind, version)
);

CREATE TABLE IF NOT EXISTS episodes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER,
  role TEXT NOT NULL,
  engine TEXT NOT NULL,
  model TEXT,
  status TEXT NOT NULL DEFAULT 'running',
  started_at TEXT NOT NULL,
  ended_at TEXT,
  summary TEXT,
  turns INTEGER NOT NULL DEFAULT 0,
  tool_calls INTEGER NOT NULL DEFAULT 0,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  transcript TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  episode_id INTEGER,
  actor TEXT NOT NULL,
  op TEXT NOT NULL,
  params TEXT NOT NULL,
  risk TEXT NOT NULL,
  decision TEXT NOT NULL,
  reason TEXT,
  result TEXT,
  error TEXT,
  duration_ms INTEGER
);

CREATE TABLE IF NOT EXISTS approvals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  episode_id INTEGER,
  actor TEXT NOT NULL,
  op TEXT NOT NULL,
  params TEXT NOT NULL,
  reason TEXT,
  why_gated TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  decided_at TEXT,
  decided_by TEXT,
  result TEXT
);

CREATE TABLE IF NOT EXISTS incidents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  opened_at TEXT NOT NULL,
  severity TEXT NOT NULL,
  kind TEXT,
  entity TEXT,
  title TEXT NOT NULL,
  details TEXT,
  status TEXT NOT NULL DEFAULT 'open',
  resolved_at TEXT,
  resolution TEXT,
  episode_id INTEGER,
  opened_by TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
  entity TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  metric TEXT NOT NULL,
  value REAL,
  ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_entity ON metrics(entity, metric, ts);

CREATE TABLE IF NOT EXISTS publishes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  mart TEXT NOT NULL,
  ts TEXT NOT NULL,
  status TEXT NOT NULL,
  row_count INTEGER,
  silver_versions TEXT NOT NULL DEFAULT '{}',
  reconciliation TEXT NOT NULL DEFAULT '{}',
  actor TEXT
);

CREATE TABLE IF NOT EXISTS catalog_stats (
  dataset TEXT PRIMARY KEY,
  platform TEXT NOT NULL,
  layer TEXT NOT NULL,
  location TEXT NOT NULL,
  row_count INTEGER,
  version TEXT,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS state (
  key TEXT PRIMARY KEY,
  value TEXT,
  updated_at TEXT NOT NULL
);
"""


class ControlPlane:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)

    # ---- low level -------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, tuple(params))

    def rows(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def row(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        found = self.rows(sql, params)
        return found[0] if found else None

    def close(self) -> None:
        self.conn.close()

    # ---- key/value state (watermarks, sim clock, pauses) ---------------------
    def get_state(self, key: str, default: Any = None) -> Any:
        r = self.row("SELECT value FROM state WHERE key = ?", (key,))
        return loads(r["value"], default) if r else default

    def set_state(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO state(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, dumps(value), now_iso()),
        )

    def delete_state(self, key: str) -> None:
        self.execute("DELETE FROM state WHERE key = ?", (key,))

    # ---- events ----------------------------------------------------------------
    def emit(self, type_: str, entity: str | None = None, payload: dict | None = None, parent_id: int | None = None) -> int:
        cur = self.execute(
            "INSERT INTO events(type, entity, payload, created_at, parent_id) VALUES (?, ?, ?, ?, ?)",
            (type_, entity, dumps(payload or {}), now_iso(), parent_id),
        )
        return int(cur.lastrowid)

    def next_event(self) -> dict | None:
        with self._lock:
            r = self.row("SELECT * FROM events WHERE status = 'pending' ORDER BY id LIMIT 1")
            if r is None:
                return None
            self.execute("UPDATE events SET status = 'processing' WHERE id = ?", (r["id"],))
            r["payload"] = loads(r["payload"], {})
            return r

    def finish_event(self, event_id: int, status: str, handler: str | None = None,
                     episode_id: int | None = None, note: str | None = None) -> None:
        self.execute(
            "UPDATE events SET status = ?, processed_at = ?, handler = COALESCE(?, handler), "
            "episode_id = COALESCE(?, episode_id), note = COALESCE(?, note) WHERE id = ?",
            (status, now_iso(), handler, episode_id, note, event_id),
        )

    def pending_events(self, type_: str | None = None, entity: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM events WHERE status IN ('pending', 'processing')", []
        if type_:
            sql += " AND type = ?"
            params.append(type_)
        if entity:
            sql += " AND entity = ?"
            params.append(entity)
        return self.rows(sql + " ORDER BY id", params)

    def events(self, limit: int = 50) -> list[dict]:
        out = self.rows("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        for r in out:
            r["payload"] = loads(r["payload"], {})
        return out

    def events_after(self, event_id: int) -> list[dict]:
        out = self.rows("SELECT * FROM events WHERE id > ? ORDER BY id", (event_id,))
        for r in out:
            r["payload"] = loads(r["payload"], {})
        return out

    # ---- batches ----------------------------------------------------------------
    def create_batch(self, batch_id: str, entity: str, status: str, staged_path: str, row_count: int,
                     schema: list[dict], source_ref: dict, kind: str = "incremental") -> None:
        ts = now_iso()
        self.execute(
            "INSERT INTO batches(batch_id, entity, kind, status, staged_path, row_count, schema, source_ref, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_id, entity, kind, status, staged_path, row_count, dumps(schema), dumps(source_ref), ts, ts),
        )

    def get_batch(self, batch_id: str) -> dict | None:
        r = self.row("SELECT * FROM batches WHERE batch_id = ?", (batch_id,))
        if r:
            r["schema"] = loads(r["schema"], [])
            r["source_ref"] = loads(r["source_ref"], {})
            r["details"] = loads(r["details"], {})
        return r

    def update_batch(self, batch_id: str, **fields_: Any) -> None:
        if "details" in fields_:
            fields_["details"] = dumps(fields_["details"])
        sets = ", ".join(f"{k} = ?" for k in fields_)
        self.execute(f"UPDATE batches SET {sets}, updated_at = ? WHERE batch_id = ?",
                     (*fields_.values(), now_iso(), batch_id))

    def batches(self, entity: str | None = None, status: str | None = None, limit: int = 50) -> list[dict]:
        sql, params = "SELECT * FROM batches WHERE 1=1", []
        if entity:
            sql += " AND entity = ?"
            params.append(entity)
        if status:
            sql += " AND status = ?"
            params.append(status)
        out = self.rows(sql + " ORDER BY rowid DESC LIMIT ?", (*params, limit))
        for r in out:
            r["schema"] = loads(r["schema"], [])
            r["source_ref"] = loads(r["source_ref"], {})
            r["details"] = loads(r["details"], {})
        return out

    # ---- versioned specs (contracts, transform rules) ---------------------------
    def put_spec(self, entity: str, kind: str, body: dict, author: str, reason: str | None) -> int:
        with self._lock:
            r = self.row("SELECT MAX(version) AS v FROM specs WHERE entity = ? AND kind = ?", (entity, kind))
            version = (r["v"] or 0) + 1
            body = dict(body, version=version)
            self.execute(
                "INSERT INTO specs(entity, kind, version, body, author, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (entity, kind, version, dumps(body), author, reason, now_iso()),
            )
            return version

    def get_spec(self, entity: str, kind: str, version: int | None = None) -> dict | None:
        if version is None:
            r = self.row("SELECT body FROM specs WHERE entity = ? AND kind = ? ORDER BY version DESC LIMIT 1",
                         (entity, kind))
        else:
            r = self.row("SELECT body FROM specs WHERE entity = ? AND kind = ? AND version = ?", (entity, kind, version))
        return loads(r["body"]) if r else None

    def spec_history(self, entity: str, kind: str, limit: int = 10) -> list[dict]:
        return self.rows(
            "SELECT version, author, reason, created_at FROM specs WHERE entity = ? AND kind = ? "
            "ORDER BY version DESC LIMIT ?", (entity, kind, limit))

    # ---- episodes -----------------------------------------------------------------
    def start_episode(self, event_id: int | None, role: str, engine: str, model: str | None = None) -> int:
        cur = self.execute(
            "INSERT INTO episodes(event_id, role, engine, model, started_at) VALUES (?, ?, ?, ?, ?)",
            (event_id, role, engine, model, now_iso()),
        )
        return int(cur.lastrowid)

    def update_episode(self, episode_id: int, **fields_: Any) -> None:
        if "transcript" in fields_:
            fields_["transcript"] = dumps(fields_["transcript"])
        sets = ", ".join(f"{k} = ?" for k in fields_)
        self.execute(f"UPDATE episodes SET {sets} WHERE id = ?", (*fields_.values(), episode_id))

    def get_episode(self, episode_id: int) -> dict | None:
        r = self.row("SELECT * FROM episodes WHERE id = ?", (episode_id,))
        if r:
            r["transcript"] = loads(r["transcript"], [])
        return r

    def episodes(self, limit: int = 50) -> list[dict]:
        return self.rows(
            "SELECT id, event_id, role, engine, model, status, started_at, ended_at, summary, turns, tool_calls, "
            "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd "
            "FROM episodes ORDER BY id DESC LIMIT ?", (limit,))

    # ---- audit & approvals ----------------------------------------------------------
    def audit(self, *, episode_id: int | None, actor: str, op: str, params: dict, risk: str, decision: str,
              reason: str | None = None, result: Any = None, error: str | None = None, duration_ms: int = 0) -> int:
        cur = self.execute(
            "INSERT INTO audit(ts, episode_id, actor, op, params, risk, decision, reason, result, error, duration_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now_iso(), episode_id, actor, op, dumps(params), risk, decision, reason,
             dumps(result) if result is not None else None, error, duration_ms),
        )
        return int(cur.lastrowid)

    def audit_log(self, limit: int = 100, episode_id: int | None = None) -> list[dict]:
        if episode_id is not None:
            out = self.rows("SELECT * FROM audit WHERE episode_id = ? ORDER BY id", (episode_id,))
        else:
            out = self.rows("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))
        for r in out:
            r["params"] = loads(r["params"], {})
            r["result"] = loads(r["result"], None)
        return out

    def create_approval(self, *, episode_id: int | None, actor: str, op: str, params: dict,
                        reason: str | None, why_gated: str) -> int:
        cur = self.execute(
            "INSERT INTO approvals(ts, episode_id, actor, op, params, reason, why_gated) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (now_iso(), episode_id, actor, op, dumps(params), reason, why_gated),
        )
        return int(cur.lastrowid)

    def approvals(self, status: str | None = None) -> list[dict]:
        if status:
            out = self.rows("SELECT * FROM approvals WHERE status = ? ORDER BY id", (status,))
        else:
            out = self.rows("SELECT * FROM approvals ORDER BY id DESC LIMIT 100")
        for r in out:
            r["params"] = loads(r["params"], {})
        return out

    def get_approval(self, approval_id: int) -> dict | None:
        r = self.row("SELECT * FROM approvals WHERE id = ?", (approval_id,))
        if r:
            r["params"] = loads(r["params"], {})
            r["result"] = loads(r["result"], None)
        return r

    def finish_approval(self, approval_id: int, status: str, result: Any) -> None:
        """approved -> executed | failed (set by the orchestrator once it has run the operation)."""
        self.execute("UPDATE approvals SET status = ?, result = ? WHERE id = ?", (status, dumps(result), approval_id))

    def decide_approval(self, approval_id: int, decision: str, by: str) -> bool:
        cur = self.execute(
            "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ? WHERE id = ? AND status = 'pending'",
            (decision, now_iso(), by, approval_id),
        )
        return cur.rowcount == 1

    # ---- incidents -------------------------------------------------------------------
    def open_incident(self, severity: str, title: str, details: str, entity: str | None,
                      episode_id: int | None, opened_by: str, kind: str | None = None) -> int:
        cur = self.execute(
            "INSERT INTO incidents(opened_at, severity, kind, entity, title, details, episode_id, opened_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now_iso(), severity, kind, entity, title, details, episode_id, opened_by),
        )
        return int(cur.lastrowid)

    def resolve_incident(self, incident_id: int, resolution: str) -> bool:
        cur = self.execute(
            "UPDATE incidents SET status = 'resolved', resolved_at = ?, resolution = ? WHERE id = ? AND status = 'open'",
            (now_iso(), resolution, incident_id),
        )
        return cur.rowcount == 1

    def incidents(self, status: str | None = None, limit: int = 50) -> list[dict]:
        if status:
            return self.rows("SELECT * FROM incidents WHERE status = ? ORDER BY id DESC LIMIT ?", (status, limit))
        return self.rows("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,))

    # ---- metrics (anomaly baselines) ---------------------------------------------------
    def add_metrics(self, entity: str, batch_id: str, metrics: dict[str, float]) -> None:
        ts = now_iso()
        with self._lock:
            for name, value in metrics.items():
                self.execute("INSERT INTO metrics(entity, batch_id, metric, value, ts) VALUES (?, ?, ?, ?, ?)",
                             (entity, batch_id, name, value, ts))

    def metric_history(self, entity: str, window: int) -> list[dict[str, Any]]:
        """Most recent `window` accepted incremental batches, oldest first, as {batch_id, metrics}."""
        batch_rows = self.rows(
            "SELECT DISTINCT m.batch_id, b.created_at FROM metrics m JOIN batches b ON b.batch_id = m.batch_id "
            "WHERE m.entity = ? AND b.kind = 'incremental' AND b.status = 'published' "
            "ORDER BY b.created_at DESC LIMIT ?", (entity, window))
        out = []
        for br in reversed(batch_rows):
            ms = self.rows("SELECT metric, value FROM metrics WHERE batch_id = ?", (br["batch_id"],))
            out.append({"batch_id": br["batch_id"], "metrics": {m["metric"]: m["value"] for m in ms}})
        return out

    # ---- gold publishes ------------------------------------------------------------------
    def record_publish(self, mart: str, status: str, row_count: int, silver_versions: dict,
                       reconciliation: dict, actor: str) -> int:
        cur = self.execute(
            "INSERT INTO publishes(mart, ts, status, row_count, silver_versions, reconciliation, actor) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (mart, now_iso(), status, row_count, dumps(silver_versions), dumps(reconciliation), actor),
        )
        return int(cur.lastrowid)

    def publishes(self, mart: str | None = None, limit: int = 20) -> list[dict]:
        if mart:
            out = self.rows("SELECT * FROM publishes WHERE mart = ? ORDER BY id DESC LIMIT ?", (mart, limit))
        else:
            out = self.rows("SELECT * FROM publishes ORDER BY id DESC LIMIT ?", (limit,))
        for r in out:
            r["silver_versions"] = loads(r["silver_versions"], {})
            r["reconciliation"] = loads(r["reconciliation"], {})
        return out

    # ---- catalog snapshot (for the dashboard) ----------------------------------------------
    def upsert_catalog_stat(self, dataset: str, platform: str, layer: str, location: str,
                            row_count: int | None, version: str | None) -> None:
        self.execute(
            "INSERT INTO catalog_stats(dataset, platform, layer, location, row_count, version, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(dataset) DO UPDATE SET row_count = excluded.row_count, "
            "version = excluded.version, updated_at = excluded.updated_at",
            (dataset, platform, layer, location, row_count, version, now_iso()),
        )

    def catalog_stats(self) -> list[dict]:
        return self.rows("SELECT * FROM catalog_stats ORDER BY dataset")
