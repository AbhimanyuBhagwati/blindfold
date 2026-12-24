"""The deterministic ETL engine.

    source --extract--> staged batch --contract gate--> bronze (Delta, append)
           --transform rules + checks + anomaly baseline (write-audit-publish)--> silver (Delta, upsert)
           --mart SQL--> gold (Snowflake ANALYTICS.MARTS) --reconciliation--> done / restore + alert

Every stage that cannot decide on its own *holds* the batch and emits an
event (``schema.drift``, ``quality.failed``, ``anomaly.detected``,
``publish.failed``). Later batches of the same entity queue behind a held one,
so an agent decides once and the queue drains with the fixed definition.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .anomaly import batch_metrics, detect
from .catalog import ENTITIES, MARTS, Entity, entity as get_entity, marts_depending_on
from .checks import run_checks
from .contracts import get_contract, get_transform, pii_columns, schema_diff
from .platforms import Platforms
from .transforms import RuleError, apply_rules
from .util import (ARROW_TYPE, DUCKDB_TYPE, WIDENINGS, arrow_schema_to_logical, jsonable, logical_from_arrow,
                   new_id, normalize_arrow, now_iso, qident, qlit, utcnow)

ANALYTICS_DB, MARTS_SCHEMA = "ANALYTICS", "MARTS"
HELD = ("held_schema", "held_quality", "held_anomaly")


def supertype(a: str, b: str) -> str:
    if a == b:
        return a
    if (a, b) in WIDENINGS:
        return b
    if (b, a) in WIDENINGS:
        return a
    return "string"


@dataclass
class Candidate:
    """A silver candidate for one batch: transformed rows, check results, metrics, anomalies."""
    con: duckdb.DuckDBPyConnection
    transform: Any
    checks: list[dict[str, Any]]
    metrics: dict[str, float]
    anomalies: list[dict[str, Any]]
    spec_versions: dict[str, int]
    error: str | None = None
    failed: list[dict[str, Any]] = field(default_factory=list)

    def report(self) -> dict[str, Any]:
        if self.error:
            return {"transform_error": self.error, "spec_versions": self.spec_versions}
        return {
            "transform": self.transform.summary(),
            "checks": self.checks,
            "failed_checks": [c["id"] for c in self.failed],
            "anomalies": self.anomalies,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "spec_versions": self.spec_versions,
        }


class Pipeline:
    def __init__(self, platforms: Platforms):
        self.p = platforms
        self.control = platforms.control
        self.settings = platforms.settings
        self.lake = platforms.lake
        self.sf = platforms.snowflake

    # ------------------------------------------------------------------ state
    def now(self) -> dt.datetime:
        sim = self.control.get_state("sim.now")
        return dt.datetime.fromisoformat(sim) if sim else utcnow()

    def paused(self, entity: str) -> bool:
        return bool(self.control.get_state(f"paused:{entity}", False))

    def watermark(self, entity: str) -> Any:
        return self.control.get_state(f"watermark:{entity}")

    # ------------------------------------------------------------------ sources
    def source_columns(self, entity: str) -> list[dict[str, Any]]:
        e = get_entity(entity)
        if e.platform == "postgres":
            return self.p.pg.columns(e.location.split(".")[-1])
        if e.platform == "snowflake":
            db, schema, table = e.location.split(".")
            return self.sf.columns(db, schema, table)
        if e.platform == "databricks":
            name = e.location.split(".", 1)[1]
            return [{"name": f.name, "type": logical_from_arrow(f.type), "nullable": True} for f in self.lake.columns(name)]
        files = self.p.landing.pending(entity)
        if not files:
            return []
        return [{"name": f["name"], "type": f["type"], "nullable": True}
                for f in arrow_schema_to_logical(self.p.landing.read(files[0]).schema)]

    def source_high_water(self, entity: str) -> Any:
        """Cheap change probe used by sensors: current max cursor / version / pending files."""
        e = get_entity(entity)
        if e.platform == "postgres":
            value = self.p.pg.scalar(f"SELECT MAX({qident(e.cursor)}) FROM public.{e.location.split('.')[-1]}")
            return _iso(value)
        if e.platform == "snowflake":
            db, schema, table = e.location.split(".")
            return _iso(self.sf.scalar(db, f"SELECT MAX({e.cursor.upper()}) FROM {db}.{schema}.{table}"))
        if e.platform == "databricks":
            return self.lake.version(e.location.split(".", 1)[1])
        return [p.name for p in self.p.landing.pending(entity)]

    def has_changes(self, entity: str) -> bool:
        e = get_entity(entity)
        hw = self.source_high_water(entity)
        if e.platform == "files":
            return bool(hw)
        wm = self.watermark(entity)
        if hw is None:
            return False
        if wm is None:
            return True
        return hw > wm

    def _read_source(self, e: Entity) -> list[tuple[pa.Table, Any, dict[str, Any]]]:
        wm = self.watermark(e.name)
        if e.platform == "postgres":
            table_name = e.location.split(".")[-1]
            if wm is None:
                data = self.p.pg.query_arrow(f"SELECT * FROM public.{table_name} ORDER BY {qident(e.cursor)}")
            else:
                since = dt.datetime.fromisoformat(wm).replace(tzinfo=dt.timezone.utc)
                data = self.p.pg.query_arrow(
                    f"SELECT * FROM public.{table_name} WHERE {qident(e.cursor)} > %s ORDER BY {qident(e.cursor)}",
                    (since,))
            if not data.num_rows:
                return []
            new_wm = _iso(pc.max(data[e.cursor]).as_py())
            return [(data, new_wm, {"from": wm, "to": new_wm})]
        if e.platform == "snowflake":
            db, schema, table = e.location.split(".")
            where = f" WHERE {e.cursor.upper()} > '{wm}'::TIMESTAMP_NTZ" if wm else ""
            data = self.sf.query_arrow(db, f"SELECT * FROM {db}.{schema}.{table}{where} ORDER BY {e.cursor.upper()}")
            if not data.num_rows:
                return []
            new_wm = _iso(pc.max(data[e.cursor]).as_py())
            return [(data, new_wm, {"from": wm, "to": new_wm})]
        if e.platform == "databricks":
            name = e.location.split(".", 1)[1]
            if wm is None:
                version = self.lake.version(name)
                data = normalize_arrow(self.lake.read(name, version=version))
            else:
                data, version = self.lake.read_changes(name, int(wm))
            if not data.num_rows:
                if version is not None:
                    self.control.set_state(f"watermark:{e.name}", version)
                return []
            return [(data, version, {"from_version": wm, "to_version": version, "via": "change_data_feed"})]
        out = []
        for path in self.p.landing.pending(e.name):
            data = self.p.landing.read(path)
            out.append((data, None, {"file": path.name}))
        return out

    # ------------------------------------------------------------------ extract
    def extract(self, entity: str) -> list[str]:
        """Pull new source data into staged batches. Returns the new batch ids."""
        e = get_entity(entity)
        if self.paused(entity):
            return []
        staged = []
        for data, new_wm, ref in self._read_source(e):
            data = normalize_arrow(data)
            kind = "initial" if self.watermark(entity) is None and e.platform != "files" else "incremental"
            if e.platform == "files" and not self.control.batches(entity=entity, limit=1):
                kind = "initial"
            batch_id = new_id(entity)
            folder = self.settings.staging_dir / entity
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{batch_id}.parquet"
            pq.write_table(data, path)
            self.control.create_batch(batch_id, entity, "staged", str(path), data.num_rows,
                                      arrow_schema_to_logical(data.schema), ref, kind=kind)
            if e.platform == "files":
                self.p.landing.mark_processed(self.settings.landing_dir / entity / ref["file"])
            else:
                self.control.set_state(f"watermark:{entity}", new_wm)
            staged.append(batch_id)
        return staged

    # ------------------------------------------------------------------ batch state machine
    def _blocker(self, batch: dict[str, Any]) -> str | None:
        # rowid follows insertion order, which is extraction order (timestamps only have second precision).
        rows = self.control.rows(
            "SELECT batch_id FROM batches WHERE entity = ? AND rowid < (SELECT rowid FROM batches WHERE batch_id = ?) "
            "AND status IN ('held_schema', 'held_quality', 'held_anomaly', 'queued') ORDER BY rowid LIMIT 1",
            (batch["entity"], batch["batch_id"]))
        return rows[0]["batch_id"] if rows else None

    def process_batch(self, batch_id: str, actor: str = "pipeline", parent_event: int | None = None,
                      emit: bool = True) -> dict[str, Any]:
        """Advance a batch as far as it can go. With emit=False (an agent driving this batch directly),
        holds are reported to the caller instead of raising new events."""
        b = self.control.get_batch(batch_id)
        if b is None:
            raise KeyError(f"unknown batch {batch_id}")
        if b["status"] in ("staged", "queued", "held_schema"):
            blocker = self._blocker(b)
            if blocker:
                self.control.update_batch(batch_id, status="queued", hold_reason=f"queued behind {blocker}")
                return {"batch_id": batch_id, "status": "queued", "behind": blocker}
            contract = get_contract(self.control, b["entity"])
            diff = schema_diff(contract, b["schema"])
            if diff["has_drift"]:
                details = dict(b["details"], schema_diff=diff)
                self.control.update_batch(batch_id, status="held_schema", hold_reason="schema drift", details=details)
                if emit:
                    self.control.emit("schema.drift", b["entity"], {"batch_id": batch_id, "rows": b["row_count"],
                                                                   **diff}, parent_id=parent_event)
                return {"batch_id": batch_id, "status": "held_schema", "schema_diff": diff}
            self.land_bronze(batch_id, actor=actor)
            b = self.control.get_batch(batch_id)
        if b["status"] in ("landed", "held_quality", "held_anomaly"):
            return self.audit_and_publish(batch_id, actor=actor, parent_event=parent_event, emit=emit)
        return {"batch_id": batch_id, "status": b["status"]}

    def drain_queue(self, entity: str, actor: str = "pipeline") -> list[dict[str, Any]]:
        results = []
        for b in reversed(self.control.batches(entity=entity, status="queued", limit=200)):
            res = self.process_batch(b["batch_id"], actor=actor, emit=True)
            results.append(res)
            if res["status"] != "published":
                break
        return results

    # ------------------------------------------------------------------ bronze
    def conform(self, data: pa.Table, contract: dict[str, Any]) -> pa.Table:
        """Apply column renames, drop ignored columns, add missing ones, cast to contract types."""
        mappings = contract.get("column_mappings") or {}
        reverse = {v: k for k, v in mappings.items()}
        present = set(data.column_names)
        con = duckdb.connect()
        try:
            con.register("raw", data)
            parts = []
            for col in contract["columns"]:
                name, duck = col["name"], DUCKDB_TYPE[col["type"]]
                src = name if name in present else reverse.get(name) if reverse.get(name) in present else None
                parts.append(f"TRY_CAST({qident(src)} AS {duck}) AS {qident(name)}" if src
                             else f"CAST(NULL AS {duck}) AS {qident(name)}")
            return normalize_arrow(con.sql(f"SELECT {', '.join(parts)} FROM raw").fetch_arrow_table())
        finally:
            con.close()

    def _unify_for_write(self, name: str, data: pa.Table, actor: str) -> pa.Table:
        """Widen types where the incoming data and the existing Delta table disagree (Delta needs one type)."""
        if not self.lake.exists(name):
            return data
        existing = {f.name: logical_from_arrow(f.type) for f in self.lake.columns(name)}
        migrate: dict[str, str] = {}
        for f in data.schema:
            old = existing.get(f.name)
            new = logical_from_arrow(f.type)
            if old is None or old == new:
                continue
            sup = supertype(old, new)
            if old != sup:
                migrate[f.name] = sup
            if new != sup:
                idx = data.schema.get_field_index(f.name)
                data = data.set_column(idx, f.name, _cast_column(data.column(idx), sup))
        if migrate:
            table = self.lake.read(name)
            for col, sup in migrate.items():
                idx = table.schema.get_field_index(col)
                table = table.set_column(idx, col, _cast_column(table.column(idx), sup))
            self.lake.overwrite(name, table, actor=actor, note=f"type widening: {migrate}")
        # Keep the existing column order / any columns the batch lacks (Delta merges schemas by name).
        return data

    def land_bronze(self, batch_id: str, actor: str = "pipeline") -> int:
        b = self.control.get_batch(batch_id)
        contract = get_contract(self.control, b["entity"])
        data = self.conform(pq.read_table(b["staged_path"]), contract)
        n = data.num_rows
        data = data.append_column("_batch_id", pa.array([batch_id] * n, type=pa.string()))
        data = data.append_column("_ingested_at", pa.array([utcnow()] * n, type=pa.timestamp("us")))
        data = data.append_column("_source", pa.array([get_entity(b["entity"]).location] * n, type=pa.string()))
        name = f"bronze.{b['entity']}"
        data = self._unify_for_write(name, data, actor)
        version = self.lake.append(name, data, actor=actor, note=f"land {batch_id}",
                                   configuration={"delta.enableChangeDataFeed": "true"})
        self.control.update_batch(batch_id, status="landed", bronze_version=version, hold_reason=None)
        return version

    # ------------------------------------------------------------------ silver (write-audit-publish)
    def candidate_rows(self, b: dict[str, Any], contract: dict[str, Any] | None = None) -> pa.Table:
        """Rows of a batch as the transform sees them: its bronze rows once landed, otherwise the staged
        source file conformed to `contract` (the current one by default; dry runs pass a proposed one)."""
        if b["bronze_version"] is not None and contract is None:
            return self.lake.read(f"bronze.{b['entity']}", where=f"_batch_id = {qlit(b['batch_id'])}")
        return self.conform(pq.read_table(b["staged_path"]), contract or get_contract(self.control, b["entity"]))

    def evaluate(self, entity: str, kind: str, rows: pa.Table, contract: dict[str, Any], spec: dict[str, Any],
                 quarantine_limit: float | None = None) -> Candidate:
        """Transform + checks + quarantine guard + anomaly baseline for one batch (nothing is written)."""
        versions = {"contract": contract.get("version"), "transform": spec.get("version")}
        con = duckdb.connect()
        con.register("bronze_rows", rows)
        con.execute("CREATE TEMP VIEW src AS SELECT * FROM bronze_rows")
        try:
            result = apply_rules(con, "src", spec["rules"], prefix="t")
        except RuleError as exc:
            return Candidate(con, None, [], {}, [], versions, error=str(exc))
        checks = run_checks(con, result.clean_view, contract["checks"], pii_columns(contract))
        limit = self.settings.policy.max_quarantine_rate if quarantine_limit is None else quarantine_limit
        checks.append({"id": "batch_quarantine_rate", "type": "max_quarantine_rate", "severity": "error",
                       "total": result.rows_in, "failing": result.rows_quarantined,
                       "failing_pct": round(result.quarantine_rate, 4), "mostly": round(1 - limit, 4),
                       "passed": result.quarantine_rate <= limit + 1e-12,
                       "details": {"by_rule": result.summary()["quarantine_by_rule"], "limit": limit}})
        metrics = batch_metrics(con, result.clean_view, contract)
        metrics["row_count"] = float(result.rows_in)
        history = self.control.metric_history(entity, self.settings.anomaly.window)
        anomalies = detect(metrics, history, contract, self.settings.anomaly) if kind == "incremental" else []
        failed = [c for c in checks if not c["passed"] and c.get("severity", "error") == "error"]
        return Candidate(con, result, checks, metrics, anomalies, versions, failed=failed)

    def build_candidate(self, batch_id: str, quarantine_limit: float | None = None) -> Candidate:
        b = self.control.get_batch(batch_id)
        entity = b["entity"]
        contract = get_contract(self.control, entity)
        spec = get_transform(self.control, entity)
        return self.evaluate(entity, b["kind"], self.candidate_rows(b), contract, spec, quarantine_limit)

    def audit_and_publish(self, batch_id: str, actor: str = "pipeline", accept_anomalies: bool = False,
                          parent_event: int | None = None, emit: bool = True,
                          quarantine_limit: float | None = None) -> dict[str, Any]:
        b = self.control.get_batch(batch_id)
        entity = b["entity"]
        cand = self.build_candidate(batch_id, quarantine_limit=quarantine_limit)
        try:
            report = cand.report()
            details = dict(b["details"], audit=report)
            if cand.error or cand.failed:
                self.control.update_batch(batch_id, status="held_quality", details=details,
                                          hold_reason="transform error" if cand.error else
                                          "failed checks: " + ", ".join(c["id"] for c in cand.failed))
                if emit:
                    self.control.emit("quality.failed", entity, {
                        "batch_id": batch_id, "rows": b["row_count"],
                        "transform_error": cand.error,
                        "failed_checks": [_brief_check(c) for c in cand.failed],
                        "quarantine_rate": report.get("transform", {}).get("quarantine_rate"),
                    }, parent_id=parent_event)
                return {"batch_id": batch_id, "status": "held_quality", "audit": report}
            if cand.anomalies and not accept_anomalies:
                self.control.update_batch(batch_id, status="held_anomaly", details=details,
                                          hold_reason="anomalies: " + ", ".join(a["kind"] for a in cand.anomalies))
                if emit:
                    self.control.emit("anomaly.detected", entity, {
                        "batch_id": batch_id, "rows": b["row_count"], "anomalies": cand.anomalies,
                        "checks_passed": True}, parent_id=parent_event)
                return {"batch_id": batch_id, "status": "held_anomaly", "audit": report}
            return self._publish_silver(b, cand, details, actor, accept_anomalies)
        finally:
            cand.con.close()

    def _publish_silver(self, b: dict[str, Any], cand: Candidate, details: dict[str, Any], actor: str,
                        accepted_anomalies: bool) -> dict[str, Any]:
        entity, batch_id = b["entity"], b["batch_id"]
        e = get_entity(entity)
        clean = normalize_arrow(cand.con.sql(f"SELECT * FROM {cand.transform.clean_view}").fetch_arrow_table())
        name = f"silver.{entity}"
        clean = self._unify_for_write(name, clean, actor)
        keys = [k for k in e.primary_key if k in clean.column_names]
        order_col = e.order_by if e.order_by in clean.column_names else None
        merge = self.lake.merge_upsert(name, clean, keys, order_col=order_col, actor=actor, note=f"publish {batch_id}")
        if cand.transform.quarantine_view:
            q = cand.con.sql(f"SELECT * FROM {cand.transform.quarantine_view}").fetch_arrow_table()
            if q.num_rows:
                q = q.append_column("_quarantined_at", pa.array([utcnow()] * q.num_rows, type=pa.timestamp("us")))
                self.lake.append(f"quarantine.{entity}", normalize_arrow(q), actor=actor, note=f"quarantine {batch_id}")
        if b["kind"] == "incremental":
            self.control.add_metrics(entity, batch_id, cand.metrics)
        if accepted_anomalies and cand.anomalies:
            details["accepted_anomalies"] = cand.anomalies
        self.control.update_batch(batch_id, status="published", silver_version=merge["version"], details=details,
                                  hold_reason=None)
        self.control.emit("silver.updated", entity, {"batch_id": batch_id, "silver_version": merge["version"],
                                                     "inserted": merge["inserted"], "updated": merge["updated"],
                                                     "quarantined": cand.transform.rows_quarantined})
        result = {"batch_id": batch_id, "status": "published", "silver_version": merge["version"],
                  "inserted": merge["inserted"], "updated": merge["updated"],
                  "quarantined": cand.transform.rows_quarantined}
        drained = self.drain_queue(entity, actor=actor)
        if drained:
            result["queue"] = [{"batch_id": d["batch_id"], "status": d["status"]} for d in drained]
        return result

    def reject_batch(self, batch_id: str, reason: str, actor: str) -> dict[str, Any]:
        b = self.control.get_batch(batch_id)
        if b["status"] in ("published", "rejected"):
            raise ValueError(f"batch {batch_id} is already {b['status']}")
        details = dict(b["details"], rejected={"by": actor, "reason": reason, "at": now_iso()})
        self.control.update_batch(batch_id, status="rejected", hold_reason=reason, details=details)
        drained = self.drain_queue(b["entity"], actor=actor)
        return {"batch_id": batch_id, "status": "rejected",
                "queue": [{"batch_id": d["batch_id"], "status": d["status"]} for d in drained]}

    # ------------------------------------------------------------------ gold
    def _silver_con(self, versions: dict[str, int] | None = None) -> tuple[duckdb.DuckDBPyConnection, dict[str, int]]:
        con = duckdb.connect()
        used: dict[str, int] = {}
        for entity in ENTITIES:
            name = f"silver.{entity}"
            if not self.lake.exists(name):
                continue
            version = (versions or {}).get(entity, self.lake.version(name))
            con.register(f"silver_{entity}", self.lake.read(name, version))
            used[entity] = version
        return con, used

    def publish_marts(self, marts: list[str] | None = None, actor: str = "pipeline", reason: str | None = None,
                      versions: dict[str, int] | None = None) -> list[dict[str, Any]]:
        targets = [m.upper() for m in marts] if marts else list(MARTS)
        con, used = self._silver_con(versions)
        results = []
        try:
            for mart_name in targets:
                mart = MARTS[mart_name]
                missing = [d for d in mart.depends_on if d not in used]
                if missing:
                    results.append({"mart": mart_name, "status": "skipped", "waiting_for": missing})
                    continue
                data = normalize_arrow(con.sql(mart.sql).fetch_arrow_table())
                had_previous = self.sf.table_exists(ANALYTICS_DB, MARTS_SCHEMA, mart_name)
                if had_previous:
                    self.sf.clone_table(ANALYTICS_DB, MARTS_SCHEMA, mart_name, f"{mart_name}__PREV")
                self.sf.replace_table(ANALYTICS_DB, MARTS_SCHEMA, mart_name, data,
                                      comment=f"{mart.description} Published by {actor}.")
                recon = self._reconcile(con, mart)
                ok = all(r["passed"] for r in recon)
                deps = {d: used[d] for d in mart.depends_on}
                if not ok:
                    if had_previous:
                        self.sf.clone_table(ANALYTICS_DB, MARTS_SCHEMA, f"{mart_name}__PREV", mart_name)
                    self.control.record_publish(mart_name, "failed", data.num_rows, deps, {"checks": recon}, actor)
                    self.control.emit("publish.failed", None, {
                        "mart": mart_name, "reconciliation": recon, "silver_versions": deps,
                        "restored_previous": had_previous})
                    results.append({"mart": mart_name, "status": "failed", "reconciliation": recon})
                    continue
                pid = self.control.record_publish(mart_name, "published", data.num_rows, deps,
                                                  {"checks": recon, "reason": reason}, actor)
                results.append({"mart": mart_name, "status": "published", "rows": data.num_rows, "publish_id": pid})
        finally:
            con.close()
        return results

    def _reconcile(self, con: duckdb.DuckDBPyConnection, mart) -> list[dict[str, Any]]:
        out = []
        for r in mart.reconciliation:
            warehouse_sql = r["mart_sql"].replace("FROM mart", f"FROM {ANALYTICS_DB}.{MARTS_SCHEMA}.{mart.name}")
            gold = self.sf.scalar(ANALYTICS_DB, warehouse_sql)
            silver = con.sql(r["silver_sql"]).fetchall()[0][0]
            gold_v, silver_v = float(gold or 0), float(silver or 0)
            out.append({"name": r["name"], "gold": jsonable(gold_v), "silver": jsonable(silver_v),
                        "passed": abs(gold_v - silver_v) <= r["tolerance"] + 1e-9})
        return out

    def verify_gold(self, mart_name: str) -> dict[str, Any] | None:
        """Re-run a mart's reconciliation against the silver versions its latest publish was built from.
        Catches gold tables changed outside the pipeline (hand edits, rogue jobs)."""
        latest = next((p for p in self.control.publishes(mart_name, limit=10) if p["status"] == "published"), None)
        if latest is None or not self.sf.table_exists(ANALYTICS_DB, MARTS_SCHEMA, mart_name):
            return None
        con, _ = self._silver_con({k: int(v) for k, v in latest["silver_versions"].items()})
        try:
            recon = self._reconcile(con, MARTS[mart_name])
        finally:
            con.close()
        rows = self.sf.row_count(ANALYTICS_DB, MARTS_SCHEMA, mart_name)
        ok = all(r["passed"] for r in recon) and rows == latest["row_count"]
        return {"mart": mart_name, "publish_id": latest["id"], "ok": ok, "reconciliation": recon,
                "rows": rows, "expected_rows": latest["row_count"], "silver_versions": latest["silver_versions"]}

    def freshness(self, entity: str) -> dict[str, Any] | None:
        """Age of the newest silver row (by the entity's order_by column) against the contract's limit."""
        contract = get_contract(self.control, entity)
        max_age = (contract.get("freshness") or {}).get("max_age_hours")
        if not max_age:
            return None
        col = (contract.get("freshness") or {}).get("column") or get_entity(entity).order_by
        name = f"silver.{entity}"
        out = {"entity": entity, "column": col, "max_age_hours": max_age, "newest": None, "age_hours": None,
               "breached": False}
        if not self.lake.exists(name):
            return out
        table = self.lake.dataset(name).to_table(columns=[col])
        newest = pc.max(table[col]).as_py() if table.num_rows else None
        if newest is None:
            return out
        age = (self.now() - newest).total_seconds() / 3600
        out.update(newest=newest.isoformat(), age_hours=round(age, 2), breached=age > max_age)
        return out

    def held_batches(self, entity: str | None = None) -> list[dict[str, Any]]:
        out = []
        for status in HELD + ("queued",):
            out += self.control.batches(entity=entity, status=status, limit=200)
        order = {r["batch_id"]: r["rowid"] for r in self.control.rows("SELECT rowid, batch_id FROM batches")}
        return sorted(out, key=lambda b: order[b["batch_id"]])

    def rollback(self, dataset: str, to_version: int, actor: str, reason: str) -> dict[str, Any]:
        layer, name = dataset.split(".", 1)
        if layer in ("bronze", "silver", "quarantine"):
            table = f"{layer}.{name}"
            current = self.lake.version(table)
            if current is None:
                raise ValueError(f"{dataset} does not exist")
            if not 0 <= to_version < current:
                raise ValueError(f"to_version must be between 0 and {current - 1} (current version {current})")
            new_version = self.lake.restore(table, to_version, actor=actor, note=reason)
            return {"dataset": dataset, "restored_to": to_version, "new_version": new_version}
        if layer == "gold":
            mart = name.upper()
            pub = self.control.row("SELECT * FROM publishes WHERE id = ? AND mart = ?", (to_version, mart))
            if pub is None:
                raise ValueError(f"no publish #{to_version} for {mart}; see get_table_history('gold.{name}')")
            versions = json.loads(pub["silver_versions"])
            res = self.publish_marts([mart], actor=actor, reason=f"rollback to publish #{to_version}: {reason}",
                                     versions=versions)
            return {"dataset": dataset, "rebuilt_from_publish": to_version, "silver_versions": versions, "result": res}
        raise ValueError("rollback supports bronze.*, silver.*, quarantine.* and gold.* datasets")

    # ------------------------------------------------------------------ catalog snapshot
    def refresh_catalog_stats(self) -> None:
        c = self.control
        for name, e in ENTITIES.items():
            try:
                if e.platform == "postgres":
                    rows = self.p.pg.scalar(f"SELECT COUNT(*) FROM public.{e.location.split('.')[-1]}")
                    version = self.watermark(name)
                elif e.platform == "snowflake":
                    db, schema, table = e.location.split(".")
                    rows, version = self.sf.row_count(db, schema, table), self.watermark(name)
                elif e.platform == "databricks":
                    raw = e.location.split(".", 1)[1]
                    rows, version = self.lake.row_count(raw), self.lake.version(raw)
                else:
                    rows, version = len(self.p.landing.pending(name)), "pending files"
                c.upsert_catalog_stat(f"source.{name}", e.platform, "source", e.location, rows,
                                      None if version is None else str(version))
            except Exception:  # noqa: BLE001 - a missing source should not break the snapshot
                pass
            for layer in ("bronze", "silver", "quarantine"):
                table = f"{layer}.{name}"
                if self.lake.exists(table):
                    c.upsert_catalog_stat(table, "databricks", layer, f"lakehouse.{table}",
                                          self.lake.row_count(table), str(self.lake.version(table)))
        for mart in MARTS:
            pubs = self.control.publishes(mart, limit=1)
            if pubs:
                c.upsert_catalog_stat(f"gold.{mart.lower()}", "snowflake", "gold",
                                      f"{ANALYTICS_DB}.{MARTS_SCHEMA}.{mart}", pubs[0]["row_count"],
                                      f"publish #{pubs[0]['id']}")

    def affected_marts(self, entities: set[str]) -> list[str]:
        return marts_depending_on(entities)


def _iso(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return value.isoformat()
    return value


def _cast_column(col: pa.ChunkedArray, logical: str) -> pa.ChunkedArray:
    if logical == "string":
        return pa.chunked_array([c.cast(pa.string()) for c in col.chunks], type=pa.string()) if col.num_chunks \
            else pa.chunked_array([], type=pa.string())
    return col.cast(ARROW_TYPE[logical])


def _brief_check(c: dict[str, Any]) -> dict[str, Any]:
    keep = ("id", "type", "column", "failing", "failing_pct", "error", "details")
    return {k: c[k] for k in keep if k in c}


def staged_preview_path(path: str) -> Path:
    return Path(path)
