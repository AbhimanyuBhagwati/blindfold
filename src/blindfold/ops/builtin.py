"""The built-in operation catalog.

Read operations return metadata (schemas, counts, profiles, check results,
history). Mutating operations change versioned specs or move batches through
the state machine; none of them takes SQL or returns rows.
"""

from __future__ import annotations

import statistics
from typing import Any

import duckdb
import pyarrow.parquet as pq

from ..catalog import ENTITIES, MARTS, entity as get_entity, lineage, marts_depending_on, parse_dataset
from ..checks import CHECK_DOCS
from ..contracts import get_contract, get_transform, pii_columns, schema_diff
from ..pipeline import ANALYTICS_DB, HELD, MARTS_SCHEMA, _brief_check
from ..profiling import profile_view
from ..specs import (apply_check_changes, apply_rule_changes, apply_schema_changes, body_hash, diff_columns,
                     diff_items, is_empty_diff, validate_pair)
from ..transforms import RULE_DOCS
from ..util import LOGICAL_TYPES, logical_from_arrow
from .registry import Op, OpContext, OpError, Registry

# ---------------------------------------------------------------------------
# parameter schemas
# ---------------------------------------------------------------------------

ENTITY = {"type": "string", "enum": sorted(ENTITIES), "description": "Entity (source table) name."}
DATASET = {"type": "string", "description": "Dataset id <layer>.<name>: source.<entity>, bronze.<entity>, "
                                            "silver.<entity>, quarantine.<entity> or gold.<mart> "
                                            f"(marts: {', '.join(m.lower() for m in MARTS)})."}
BATCH = {"type": "string", "description": "Batch id, e.g. orders-20261209T101500-ab12."}
COLUMNS = {"type": "array", "items": {"type": "string"}, "maxItems": 40,
           "description": "Restrict to these columns (default: all)."}

RULE = {"type": "object", "description": "A transform rule: {id?, type, ...params}. Optional 'before': <rule id> "
                                         "inserts it before that rule; an existing id is replaced in place.",
        "properties": {"id": {"type": "string"}, "type": {"type": "string", "enum": sorted(RULE_DOCS)},
                       "before": {"type": "string"}},
        "required": ["type"]}
TRANSFORM_CHANGES = {"type": "object", "additionalProperties": False,
                     "description": "Changes to the transform spec: rules to add or replace (upsert) and rule ids "
                                    "to remove.",
                     "properties": {"upsert": {"type": "array", "items": RULE, "maxItems": 12},
                                    "remove": {"type": "array", "items": {"type": "string"}, "maxItems": 12}}}
CHECK = {"type": "object", "description": "A contract check: {id, type, severity?, mostly?, ...params}.",
         "properties": {"id": {"type": "string"}, "type": {"type": "string", "enum": sorted(CHECK_DOCS)}},
         "required": ["id", "type"]}
CHECK_CHANGES = {"type": "object", "additionalProperties": False,
                 "description": "Changes to the contract's checks: checks to add or replace (upsert by id) and check "
                                "ids to remove.",
                 "properties": {"upsert": {"type": "array", "items": CHECK, "maxItems": 12},
                                "remove": {"type": "array", "items": {"type": "string"}, "maxItems": 12}}}
SCHEMA_CHANGES = {
    "type": "object", "additionalProperties": False,
    "description": "Schema evolution of the contract.",
    "properties": {
        "add_columns": {"type": "array", "maxItems": 10, "description": "New contract columns. Tag anything that "
                        "can identify a person with 'pii' (and add a hash/mask rule for it).",
                        "items": {"type": "object", "additionalProperties": False, "required": ["name", "type"],
                                  "properties": {"name": {"type": "string"},
                                                 "type": {"type": "string", "enum": list(LOGICAL_TYPES)},
                                                 "tags": {"type": "array", "items": {"enum": ["pii", "free_text"]}}}}},
        "change_types": {"type": "array", "maxItems": 10, "description": "Change a contract column's type.",
                         "items": {"type": "object", "additionalProperties": False, "required": ["column", "type"],
                                   "properties": {"column": {"type": "string"},
                                                  "type": {"type": "string", "enum": list(LOGICAL_TYPES)}}}},
        "map_columns": {"type": "array", "maxItems": 10, "description": "Incoming column `source` feeds contract "
                        "column `target` (use for renames at the source).",
                        "items": {"type": "object", "additionalProperties": False, "required": ["source", "target"],
                                  "properties": {"source": {"type": "string"}, "target": {"type": "string"}}}},
        "ignore_columns": {"type": "array", "maxItems": 10, "items": {"type": "string"},
                           "description": "Incoming columns to drop on purpose (not part of the contract)."},
        "retire_columns": {"type": "array", "maxItems": 10, "items": {"type": "string"},
                           "description": "Contract columns the source no longer sends; kept, NULL from now on."},
    },
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _batch(ctx: OpContext, batch_id: str) -> dict[str, Any]:
    b = ctx.control.get_batch(batch_id)
    if b is None:
        raise OpError(f"unknown batch {batch_id!r}; use list_batches to find batch ids")
    return b


def _brief_batch(b: dict[str, Any]) -> dict[str, Any]:
    return {"batch_id": b["batch_id"], "entity": b["entity"], "kind": b["kind"], "status": b["status"],
            "rows": b["row_count"], "hold_reason": b.get("hold_reason"), "created_at": b["created_at"],
            "source_ref": b.get("source_ref")}


def _brief_result(ctx: OpContext, res: dict[str, Any]) -> dict[str, Any]:
    """Compact view of a pipeline result (process / publish / reject) for the agent."""
    out = {k: res[k] for k in ("batch_id", "status", "behind", "inserted", "updated", "quarantined",
                               "silver_version", "queue") if k in res}
    if res.get("schema_diff"):
        out["schema_diff"] = res["schema_diff"]
    audit = res.get("audit") or {}
    if audit:
        if audit.get("transform_error"):
            out["transform_error"] = audit["transform_error"]
        failed = [c for c in audit.get("checks", []) if c["id"] in set(audit.get("failed_checks", []))]
        out["failed_checks"] = [_brief_check(c) for c in failed]
        out["anomalies"] = audit.get("anomalies", [])
        if audit.get("transform"):
            t = audit["transform"]
            out["transform"] = {k: t[k] for k in ("rows_in", "rows_out", "rows_quarantined", "quarantine_rate",
                                                 "duplicates_removed", "quarantine_by_rule")}
    if res.get("status") == "queued":
        out["note"] = f"queued behind held batch {res.get('behind')}; resolve that one first"
    return out


def _brief_publish(p: dict[str, Any]) -> dict[str, Any]:
    return {"publish_id": p["id"], "ts": p["ts"], "status": p["status"], "rows": p["row_count"],
            "silver_versions": p["silver_versions"], "actor": p["actor"],
            "reconciliation": (p.get("reconciliation") or {}).get("checks")}


def _changes_summary(plan: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("rule_diff", "check_diff"):
        d = plan.get(key)
        if d and not is_empty_diff(d):
            out[key] = {"added": [i["id"] for i in d["added"]], "removed": [i["id"] for i in d["removed"]],
                        "changed": [c["id"] for c in d["changed"]]}
    if plan.get("column_diff") and not is_empty_diff(plan["column_diff"]):
        out["column_diff"] = plan["column_diff"]
    return out


def _proposed(ctx: OpContext, entity: str, args: dict[str, Any]) -> tuple[dict, dict, dict, dict]:
    contract, spec = get_contract(ctx.control, entity), get_transform(ctx.control, entity)
    new_contract = apply_check_changes(apply_schema_changes(contract, args.get("schema_changes")),
                                       args.get("check_changes"))
    new_spec = apply_rule_changes(spec, args.get("transform_changes"))
    return contract, spec, new_contract, new_spec


# ---------------------------------------------------------------------------
# read operations
# ---------------------------------------------------------------------------

def op_list_datasets(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    pipe = ctx.pipeline
    sources = [{"dataset": f"source.{n}", "platform": e.platform, "location": e.location, "owner": e.owner,
                "primary_key": list(e.primary_key), "paused": pipe.paused(n), "description": e.description}
               for n, e in ENTITIES.items()]
    lake = []
    for n in ENTITIES:
        for layer in ("bronze", "silver", "quarantine"):
            t = f"{layer}.{n}"
            if pipe.lake.exists(t):
                lake.append({"dataset": t, "location": f"lakehouse.{t}", "rows": pipe.lake.row_count(t),
                             "version": pipe.lake.version(t)})
    gold = []
    for m in MARTS.values():
        pubs = ctx.control.publishes(m.name, limit=1)
        gold.append({"dataset": f"gold.{m.name.lower()}", "location": f"{ANALYTICS_DB}.{MARTS_SCHEMA}.{m.name}",
                     "depends_on": [f"silver.{d}" for d in m.depends_on], "description": m.description,
                     "last_publish": _brief_publish(pubs[0]) if pubs else None})
    return {"sources": sources, "lakehouse_tables": lake, "gold_marts": gold,
            "flow": "source -> bronze (Delta, append) -> silver (Delta, upsert; bad rows -> quarantine) -> "
                    "gold (Snowflake ANALYTICS.MARTS)"}


def op_describe_dataset(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    layer, name = parse_dataset(args["dataset"])
    pipe = ctx.pipeline
    ds = f"gold.{name.lower()}" if layer == "gold" else f"{layer}.{name}"
    edges = lineage()
    out: dict[str, Any] = {"dataset": ds, "layer": layer,
                           "upstream": [a for a, b in edges if b == ds], "downstream": [b for a, b in edges if a == ds]}
    if layer == "source":
        e = get_entity(name)
        out.update(platform=e.platform, location=e.location, owner=e.owner, description=e.description,
                   primary_key=list(e.primary_key), order_by=e.order_by, columns=pipe.source_columns(name),
                   watermark=pipe.watermark(name), high_water=pipe.source_high_water(name), paused=pipe.paused(name))
    elif layer == "gold":
        m = MARTS[name]
        exists = pipe.sf.table_exists(ANALYTICS_DB, MARTS_SCHEMA, name)
        out.update(platform="snowflake", location=f"{ANALYTICS_DB}.{MARTS_SCHEMA}.{name}", description=m.description,
                   exists=exists,
                   columns=pipe.sf.columns(ANALYTICS_DB, MARTS_SCHEMA, name) if exists else [],
                   rows=pipe.sf.row_count(ANALYTICS_DB, MARTS_SCHEMA, name) if exists else 0,
                   reconciliation_checks=[r["name"] for r in m.reconciliation],
                   recent_publishes=[_brief_publish(p) for p in ctx.control.publishes(name, limit=3)])
    else:
        t = f"{layer}.{name}"
        if not pipe.lake.exists(t):
            out["exists"] = False
            return out
        out.update(platform="databricks", location=f"lakehouse.{t}", exists=True,
                   columns=[{"name": f.name, "type": logical_from_arrow(f.type)} for f in pipe.lake.columns(t)],
                   rows=pipe.lake.row_count(t), version=pipe.lake.version(t),
                   recent_commits=pipe.lake.history(t, 5))
    return out


def op_get_contract(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    return {"contract": get_contract(ctx.control, args["entity"]),
            "history": ctx.control.spec_history(args["entity"], "contract", 5)}


def op_get_transform_spec(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    return {"transform": get_transform(ctx.control, args["entity"]),
            "history": ctx.control.spec_history(args["entity"], "transform", 5)}


def op_list_batches(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    rows = ctx.control.batches(entity=args.get("entity"), status=args.get("status"), limit=args.get("limit", 10))
    return {"batches": [_brief_batch(b) for b in rows]}


def op_get_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    b = _batch(ctx, args["batch_id"])
    out = _brief_batch(b)
    out.update(schema=b["schema"], bronze_version=b["bronze_version"], silver_version=b["silver_version"],
               details=b["details"])
    if b["status"] in HELD:
        out["queued_behind_this"] = [q["batch_id"] for q in ctx.control.batches(entity=b["entity"], status="queued",
                                                                                 limit=50)
                                     if b["batch_id"] in (q.get("hold_reason") or "")]
    return out


def _tags_for_raw(contract: dict[str, Any], raw_columns: list[str]) -> dict[str, list[str]]:
    mappings = contract.get("column_mappings") or {}
    by_name = {c["name"]: c.get("tags") or [] for c in contract["columns"]}
    return {col: by_name[mappings.get(col, col)] for col in raw_columns if by_name.get(mappings.get(col, col))}


def op_profile_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    b = _batch(ctx, args["batch_id"])
    contract = get_contract(ctx.control, b["entity"])
    stage = args.get("stage", "raw")
    if stage == "raw":
        raw = pq.read_table(b["staged_path"])
        tags = _tags_for_raw(contract, raw.column_names)
        con = duckdb.connect()
        try:
            con.register("raw_rows", raw)
            prof = profile_view(con, "raw_rows", {c for c, t in tags.items() if "pii" in t}, tags, args.get("columns"))
        finally:
            con.close()
        note = "raw: the batch exactly as the source delivered it (source column names and types)"
    else:
        cand = ctx.pipeline.build_candidate(b["batch_id"])
        try:
            if cand.error:
                raise OpError(f"the current transform fails on this batch: {cand.error}")
            tags = {c["name"]: c.get("tags") or [] for c in contract["columns"] if c.get("tags")}
            prof = profile_view(cand.con, cand.transform.clean_view, pii_columns(contract), tags, args.get("columns"))
        finally:
            cand.con.close()
        note = "clean: the batch after the current transform rules (what silver would receive)"
    return {"batch_id": b["batch_id"], "entity": b["entity"], "stage": stage, "note": note, **prof}


def op_profile_dataset(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    layer, name = parse_dataset(args["dataset"])
    pipe = ctx.pipeline
    if layer == "source":
        raise OpError("sources are only read by extraction; profile a batch of it with profile_batch")
    if layer == "gold":
        data = pipe.sf.query_arrow(ANALYTICS_DB, f"SELECT * FROM {ANALYTICS_DB}.{MARTS_SCHEMA}.{name}")
        pii: set[str] = set()
        tags: dict[str, list[str]] = {}
    else:
        t = f"{layer}.{name}"
        if not pipe.lake.exists(t):
            raise OpError(f"{t} does not exist yet")
        data = pipe.lake.read(t, version=args.get("version"))
        contract = get_contract(ctx.control, name)
        pii = pii_columns(contract)
        tags = {c["name"]: c.get("tags") or [] for c in contract["columns"] if c.get("tags")}
    columns = args.get("columns")
    if columns is None and layer == "quarantine":
        columns = [c for c in data.column_names if not c.startswith("_") or c == "_quarantine_reason"]
    con = duckdb.connect()
    try:
        con.register("ds", data)
        prof = profile_view(con, "ds", pii, tags, columns)
    finally:
        con.close()
    return {"dataset": args["dataset"], "version": args.get("version"), **prof}


def op_get_metric_history(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    hist = ctx.control.metric_history(args["entity"], args.get("window", 6))
    values: dict[str, list[float]] = {}
    for h in hist:
        for k, v in h["metrics"].items():
            if v is not None:
                values.setdefault(k, []).append(v)
    return {"entity": args["entity"], "published_batches": len(hist),
            "baseline_median": {k: round(statistics.median(v), 4) for k, v in sorted(values.items())},
            "batches": [{"batch_id": h["batch_id"], "metrics": {k: round(v, 4) for k, v in sorted(h["metrics"].items())
                                                               if v is not None}} for h in hist]}


def op_get_table_history(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    layer, name = parse_dataset(args["dataset"])
    limit = args.get("limit", 10)
    if layer == "source":
        raise OpError("source history is not tracked here; see list_batches for what was extracted")
    if layer == "gold":
        return {"dataset": args["dataset"], "note": "gold versions are publishes; rollback_dataset can rebuild a mart "
                                                    "from the silver versions a publish recorded",
                "publishes": [_brief_publish(p) for p in ctx.control.publishes(name, limit=limit)]}
    t = f"{layer}.{name}"
    if not ctx.pipeline.lake.exists(t):
        raise OpError(f"{t} does not exist yet")
    return {"dataset": t, "current_version": ctx.pipeline.lake.version(t),
            "commits": ctx.pipeline.lake.history(t, limit)}


def op_get_source_status(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    pipe, name = ctx.pipeline, args["entity"]
    e = get_entity(name)
    out: dict[str, Any] = {"entity": name, "platform": e.platform, "location": e.location, "owner": e.owner,
                           "paused": pipe.paused(name), "sim_now": pipe.now().isoformat(),
                           "watermark": pipe.watermark(name)}
    try:
        out["high_water"] = pipe.source_high_water(name)
        out["has_unextracted_changes"] = pipe.has_changes(name)
    except Exception as exc:  # noqa: BLE001 - a broken source is exactly what this op diagnoses
        out["source_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
    out["freshness"] = pipe.freshness(name)
    out["held_or_queued_batches"] = [_brief_batch(b) for b in pipe.held_batches(name)]
    out["recent_batches"] = [_brief_batch(b) for b in ctx.control.batches(entity=name, limit=5)]
    return out


def op_list_incidents(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    status = args.get("status", "open")
    return {"incidents": ctx.control.incidents(None if status == "all" else status, limit=args.get("limit", 20))}


def op_list_approvals(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    status = args.get("status", "pending")
    rows = ctx.control.approvals(None if status == "all" else status)
    return {"approvals": [{k: a[k] for k in ("id", "ts", "actor", "op", "reason", "why_gated", "status",
                                             "decided_by")} | {"entity": a["params"].get("entity"),
                                                               "batch_id": a["params"].get("batch_id")}
                          for a in rows[:30]]}


def op_dry_run_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    b = _batch(ctx, args["batch_id"])
    entity = b["entity"]
    contract, spec, new_contract, new_spec = _proposed(ctx, entity, args)
    validate_pair(new_contract, new_spec)
    drift = schema_diff(new_contract, b["schema"])
    rows = ctx.pipeline.conform(pq.read_table(b["staged_path"]), new_contract)
    cand = ctx.pipeline.evaluate(entity, b["kind"], rows, new_contract, new_spec)
    try:
        report = cand.report()
    finally:
        cand.con.close()
    failed = [] if cand.error else cand.failed
    keys = {"contract": body_hash(new_contract), "transform": body_hash(new_spec)}
    would_publish = not drift["has_drift"] and not cand.error and not failed and not cand.anomalies
    outcome = {"batch_id": b["batch_id"], "would_publish": would_publish,
               "failed_checks": [c["id"] for c in failed], "anomalies": [a["kind"] for a in cand.anomalies]}
    for kind, h in keys.items():
        ctx.evidence[f"{entity}:{kind}:{h}"] = outcome
    out: dict[str, Any] = {
        "batch_id": b["batch_id"], "entity": entity, "batch_status": b["status"],
        "based_on": {"contract_version": contract["version"], "transform_version": spec["version"]},
        "would_publish": would_publish,
        "schema_drift_remaining": drift if drift["has_drift"] else None,
    }
    if cand.error:
        out["transform_error"] = cand.error
    else:
        t = report["transform"]
        out["transform"] = {k: t[k] for k in ("rows_in", "rows_out", "rows_quarantined", "quarantine_rate",
                                             "duplicates_removed", "quarantine_by_rule")}
        out["failed_checks"] = [_brief_check(c) for c in failed]
        out["warnings"] = [_brief_check(c) for c in report["checks"]
                           if not c["passed"] and c.get("severity") == "warn"]
        out["passed_checks"] = [c["id"] for c in report["checks"] if c["passed"]]
        out["anomalies"] = cand.anomalies
        out["metrics"] = report["metrics"]
    out["changes"] = _changes_summary({"rule_diff": diff_items(spec["rules"], new_spec["rules"]),
                                       "check_diff": diff_items(contract["checks"], new_contract["checks"]),
                                       "column_diff": diff_columns(contract, new_contract)})
    out["next"] = ("apply exactly these change sets with update_contract (schema_changes/check_changes) and "
                   "update_transform (transform_changes), contract first, then retry_batch")
    return out


# ---------------------------------------------------------------------------
# mutating operations
# ---------------------------------------------------------------------------

def prep_update_transform(ctx: OpContext, args: dict) -> dict[str, Any]:
    entity = args["entity"]
    contract, spec = get_contract(ctx.control, entity), get_transform(ctx.control, entity)
    new_spec = apply_rule_changes(spec, args["transform_changes"])
    validate_pair(contract, new_spec)
    diff = diff_items(spec["rules"], new_spec["rules"])
    if is_empty_diff(diff):
        raise OpError("these changes do not change the transform spec")
    plan = {"entity": entity, "kind": "transform", "base_version": spec["version"], "body": new_spec,
            "hash": body_hash(new_spec), "rule_diff": diff}
    plan["summary"] = _changes_summary(plan)
    plan["diff"] = diff
    return plan


def op_update_transform(ctx: OpContext, args: dict, plan: dict) -> dict[str, Any]:
    body = {k: v for k, v in plan["body"].items() if k != "version"}
    version = ctx.control.put_spec(plan["entity"], "transform", body, author=ctx.actor, reason=args["reason"])
    return {"entity": plan["entity"], "transform_version": version, "previous_version": plan["base_version"],
            "changes": plan["summary"],
            "next": "retry_batch the held batch to run it with the new spec"}


def prep_update_contract(ctx: OpContext, args: dict) -> dict[str, Any]:
    entity = args["entity"]
    if not args.get("schema_changes") and not args.get("check_changes"):
        raise OpError("give schema_changes and/or check_changes")
    contract, spec = get_contract(ctx.control, entity), get_transform(ctx.control, entity)
    new_contract = apply_check_changes(apply_schema_changes(contract, args.get("schema_changes")),
                                       args.get("check_changes"))
    validate_pair(new_contract, spec)
    column_diff = diff_columns(contract, new_contract)
    check_diff = diff_items(contract["checks"], new_contract["checks"])
    if is_empty_diff(column_diff) and is_empty_diff(check_diff):
        raise OpError("these changes do not change the contract")
    _screen_new_columns(ctx, entity, column_diff["added"], new_contract)
    plan = {"entity": entity, "kind": "contract", "base_version": contract["version"], "body": new_contract,
            "hash": body_hash(new_contract), "column_diff": column_diff, "check_diff": check_diff}
    plan["summary"] = _changes_summary(plan)
    return plan


def _screen_new_columns(ctx: OpContext, entity: str, added: list[dict[str, Any]], contract: dict[str, Any]) -> None:
    """A new column that looks like PII must be tagged as such. Screens it on the latest batch that has it."""
    if not added:
        return
    mappings = contract.get("column_mappings") or {}
    reverse = {v: k for k, v in mappings.items()}
    candidates = ctx.pipeline.held_batches(entity) + ctx.control.batches(entity=entity, limit=5)
    for col in added:
        if "pii" in (col.get("tags") or []):
            continue
        raw_name = reverse.get(col["name"], col["name"])
        batch = next((b for b in candidates if any(c["name"] == raw_name for c in b["schema"])), None)
        if batch is None:
            continue
        raw = pq.read_table(batch["staged_path"], columns=[raw_name])
        con = duckdb.connect()
        try:
            con.register("raw_rows", raw)
            prof = profile_view(con, "raw_rows", set(), {}, [raw_name])["columns"].get(raw_name, {})
        finally:
            con.close()
        patterns = prof.get("patterns") or {}
        if prof.get("pii_suspected") or patterns.get("email", 0) > 0.3 or patterns.get("phone", 0) > 0.3:
            raise OpError(f"column {col['name']!r} looks like personal data in batch {batch['batch_id']} "
                          f"(patterns {patterns}); add it with tags ['pii'] and a hash_column or mask_pii rule")


def op_update_contract(ctx: OpContext, args: dict, plan: dict) -> dict[str, Any]:
    body = {k: v for k, v in plan["body"].items() if k != "version"}
    version = ctx.control.put_spec(plan["entity"], "contract", body, author=ctx.actor, reason=args["reason"])
    return {"entity": plan["entity"], "contract_version": version, "previous_version": plan["base_version"],
            "changes": plan["summary"], "next": "retry_batch the held batch to run it with the new contract"}


def op_retry_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    b = _batch(ctx, args["batch_id"])
    if b["status"] not in HELD + ("queued", "staged"):
        raise OpError(f"batch is {b['status']}; only held, queued or staged batches can be retried")
    res = ctx.pipeline.process_batch(b["batch_id"], actor=ctx.actor, parent_event=ctx.event_id, emit=True)
    return _brief_result(ctx, res)


def op_release_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    b = _batch(ctx, args["batch_id"])
    if b["status"] not in ("held_anomaly", "held_quality"):
        raise OpError(f"batch is {b['status']}; release_batch applies to held_anomaly or held_quality batches")
    accept = set(args["accept"])
    res = ctx.pipeline.audit_and_publish(b["batch_id"], actor=ctx.actor, accept_anomalies="anomalies" in accept,
                                         parent_event=ctx.event_id, emit=True,
                                         quarantine_limit=1.0 if "quarantine_rate" in accept else None)
    return _brief_result(ctx, res)


def op_reject_batch(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    _batch(ctx, args["batch_id"])
    return _brief_result(ctx, ctx.pipeline.reject_batch(args["batch_id"], args["reason"], ctx.actor))


def op_republish_marts(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    marts = [m.upper() for m in args.get("marts") or []] or None
    unknown = [m for m in marts or [] if m not in MARTS]
    if unknown:
        raise OpError(f"unknown marts {unknown}; marts are {[m.lower() for m in MARTS]}")
    return {"results": ctx.pipeline.publish_marts(marts, actor=ctx.actor, reason=args["reason"])}


def op_rollback_dataset(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    layer, name = parse_dataset(args["dataset"])
    res = ctx.pipeline.rollback(args["dataset"], args["to_version"], actor=ctx.actor, reason=args["reason"])
    if layer == "silver":
        res["republished"] = ctx.pipeline.publish_marts(marts_depending_on({name}), actor=ctx.actor,
                                                        reason=f"after rollback of {args['dataset']}")
    return res


def op_pause_source(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    ctx.control.set_state(f"paused:{args['entity']}", True)
    return {"entity": args["entity"], "paused": True, "note": "extraction stops until resume_source"}


def op_resume_source(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    ctx.control.delete_state(f"paused:{args['entity']}")
    return {"entity": args["entity"], "paused": False}


def op_open_incident(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    details = args["details"]
    if args.get("recommended_actions"):
        details += "\n\nRecommended actions:\n" + "\n".join(f"- {a}" for a in args["recommended_actions"])
    iid = ctx.control.open_incident(args["severity"], args["title"], details, args.get("entity"), ctx.episode_id,
                                    ctx.actor, kind=args["kind"])
    return {"incident_id": iid, "status": "open"}


def op_resolve_incident(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    if not ctx.control.resolve_incident(args["incident_id"], args["resolution"]):
        raise OpError(f"incident {args['incident_id']} is not open")
    return {"incident_id": args["incident_id"], "status": "resolved"}


def op_finish_episode(ctx: OpContext, args: dict, plan: Any) -> dict[str, Any]:
    ctx.finished = {"outcome": args["outcome"], "summary": args["summary"]}
    return {"ok": True, "episode": "finished"}


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------

def build_registry(policy) -> Registry:
    r = Registry(policy)
    add = r.register

    add(Op("list_datasets", "List every dataset on the platform: the five sources (Postgres, Snowflake, "
           "Databricks/Delta, CSV files), the bronze/silver/quarantine Delta tables with row counts and versions, "
           "and the gold marts in Snowflake with their last publish.", {}, op_list_datasets))
    add(Op("describe_dataset", "Schema, size, version, lineage (upstream/downstream) and recent commits or "
           "publishes of one dataset. Never returns rows.", {"dataset": DATASET}, op_describe_dataset,
           required=("dataset",)))
    add(Op("get_contract", "The entity's current data contract (expected columns with types and pii/free_text "
           "tags, column mappings, ignored columns, quality checks, freshness) and its version history.",
           {"entity": ENTITY}, op_get_contract, required=("entity",)))
    add(Op("get_transform_spec", "The entity's current transform spec (ordered cleaning rules) and its version "
           "history.", {"entity": ENTITY}, op_get_transform_spec, required=("entity",)))
    add(Op("list_batches", "Recent batches (newest first) with status: staged, queued, held_schema, held_quality, "
           "held_anomaly, landed, published or rejected.",
           {"entity": ENTITY, "status": {"type": "string", "enum": ["staged", "queued", "held_schema",
                                                                   "held_quality", "held_anomaly", "landed",
                                                                   "published", "rejected"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50}}, op_list_batches))
    add(Op("get_batch", "Everything known about one batch: status, hold reason, delivered schema, schema diff, "
           "and the full audit report (transform step counts, every check result, metrics, anomalies).",
           {"batch_id": BATCH}, op_get_batch, required=("batch_id",)))
    add(Op("profile_batch", "Privacy-preserving profile of a batch's columns: type, null %, distinct count, "
           "min/max/mean for non-PII numbers and dates, text length and pattern classes (email, phone, iso_date, "
           "slash_date with day/month evidence and the date range each reading would give, integer, decimal ...), "
           "and the value domain (<= 20 values) of non-PII categorical columns (never of date-, number- or "
           "id-like text). stage 'raw' (default) profiles the batch as delivered by the source; "
           "'clean' profiles it after the current transform rules.",
           {"batch_id": BATCH, "columns": COLUMNS, "stage": {"type": "string", "enum": ["raw", "clean"]}},
           op_profile_batch, required=("batch_id",)))
    add(Op("profile_dataset", "Privacy-preserving profile (same shape as profile_batch) of a bronze, silver, "
           "quarantine or gold dataset, optionally at an older Delta version. For quarantine tables the "
           "_quarantine_reason column says which rule diverted the rows.",
           {"dataset": DATASET, "columns": COLUMNS, "version": {"type": "integer", "minimum": 0}},
           op_profile_dataset, required=("dataset",)))
    add(Op("get_metric_history", "Metrics of the entity's recently published batches (row_count, null_rate.<col>, "
           "mean.<col>) and their medians: the baseline used for anomaly detection.",
           {"entity": ENTITY, "window": {"type": "integer", "minimum": 1, "maximum": 20}}, op_get_metric_history,
           required=("entity",)))
    add(Op("get_table_history", "Version history of a Delta table (operation, actor, note, row metrics per "
           "commit) or the publish history of a gold mart.",
           {"dataset": DATASET, "limit": {"type": "integer", "minimum": 1, "maximum": 30}}, op_get_table_history,
           required=("dataset",)))
    add(Op("get_source_status", "Health of one source: watermark vs current high-water mark, unextracted changes, "
           "silver freshness against the contract, held/queued batches, recent batches, paused flag.",
           {"entity": ENTITY}, op_get_source_status, required=("entity",)))
    add(Op("list_incidents", "Incidents (default: open ones).",
           {"status": {"type": "string", "enum": ["open", "resolved", "all"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50}}, op_list_incidents))
    add(Op("list_approvals", "Approval requests (default: pending ones), so you do not file duplicates.",
           {"status": {"type": "string", "enum": ["pending", "approved", "executed", "rejected", "failed", "all"]}},
           op_list_approvals))
    add(Op("dry_run_batch", "Evaluate proposed changes on a batch without writing anything: applies the change sets "
           "to copies of the current contract and transform spec, re-reads the batch with them, and reports "
           "remaining schema drift, transform counts (rows in/out/quarantined, by rule), every failed check, "
           "anomalies and whether the batch would publish. Required before update_contract / update_transform: "
           "those only accept change sets that were dry-run in this episode. Omit all change sets to evaluate "
           "the current specs.",
           {"batch_id": BATCH, "transform_changes": TRANSFORM_CHANGES, "check_changes": CHECK_CHANGES,
            "schema_changes": SCHEMA_CHANGES}, op_dry_run_batch, required=("batch_id",)))

    add(Op("update_contract", "Publish a new contract version from schema_changes and/or check_changes (exactly "
           "as dry-run). Additive or tightening changes apply at once; loosening ones (removing or relaxing an "
           "error check, accepting new values, narrowing types, retiring columns, removing a pii tag) are parked "
           "for human approval. Apply contract changes before transform changes that depend on them.",
           {"entity": ENTITY, "schema_changes": SCHEMA_CHANGES, "check_changes": CHECK_CHANGES},
           op_update_contract, required=("entity",), prepare=prep_update_contract, mutating=True, risk="medium",
           evidence="contract"))
    add(Op("update_transform", "Publish a new transform spec version from transform_changes (exactly as "
           "dry-run). Removing privacy, dedupe or quarantine rules needs human approval; rewriting a primary "
           "key is denied.",
           {"entity": ENTITY, "transform_changes": TRANSFORM_CHANGES}, op_update_transform,
           required=("entity", "transform_changes"), prepare=prep_update_transform, mutating=True, risk="medium",
           evidence="transform"))
    add(Op("retry_batch", "Re-run a held (or queued) batch through the pipeline with the current specs. Returns "
           "the new status: published (with insert/update/quarantine counts and any queued batches that drained "
           "behind it) or held again with the reasons.",
           {"batch_id": BATCH}, op_retry_batch, required=("batch_id",), mutating=True, risk="medium"))
    add(Op("release_batch", "Publish a held batch while accepting what held it: 'anomalies' (only for a batch "
           "that passed every check; the metrics are valid but unusual) and/or 'quarantine_rate' (publish although "
           "more rows than the limit were quarantined; needs human approval).",
           {"batch_id": BATCH, "accept": {"type": "array", "minItems": 1, "uniqueItems": True,
                                         "items": {"type": "string", "enum": ["anomalies", "quarantine_rate"]}}},
           op_release_batch, required=("batch_id", "accept"), mutating=True, risk="medium"))
    add(Op("reject_batch", "Reject a held batch for good: its rows never reach silver and the batches queued "
           "behind it continue. Needs human approval.",
           {"batch_id": BATCH}, op_reject_batch, required=("batch_id",), mutating=True, risk="high"))
    add(Op("republish_marts", "Rebuild gold marts in Snowflake from the current silver tables, with "
           "reconciliation checks (default: all marts).",
           {"marts": {"type": "array", "items": {"type": "string", "enum": sorted(m.lower() for m in MARTS)}}},
           op_republish_marts, mutating=True, risk="medium"))
    add(Op("rollback_dataset", "Restore a bronze/silver/quarantine Delta table to an earlier version (dependent "
           "marts are rebuilt), or rebuild a gold mart from the silver versions recorded by an earlier publish "
           "(to_version = publish id). Needs human approval.",
           {"dataset": DATASET, "to_version": {"type": "integer", "minimum": 0}}, op_rollback_dataset,
           required=("dataset", "to_version"), mutating=True, risk="high"))
    add(Op("pause_source", "Stop extracting from a source (e.g. it is delivering garbage) until resume_source.",
           {"entity": ENTITY}, op_pause_source, required=("entity",), mutating=True, risk="medium"))
    add(Op("resume_source", "Resume extraction from a paused source.", {"entity": ENTITY}, op_resume_source,
           required=("entity",), mutating=True, risk="low"))
    add(Op("open_incident", "Open an incident for humans: what is wrong, the evidence, impact, and what a person "
           "should decide or do. Use it whenever you cannot fully resolve something yourself.",
           {"title": {"type": "string", "maxLength": 160},
            "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            "kind": {"type": "string", "enum": ["schema", "quality", "anomaly", "freshness", "gold", "pipeline",
                                                "privacy", "other"]},
            "entity": ENTITY,
            "details": {"type": "string", "maxLength": 4000},
            "recommended_actions": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 6}},
           op_open_incident, required=("title", "severity", "kind", "details")))
    add(Op("resolve_incident", "Resolve an open incident once the cause is fixed.",
           {"incident_id": {"type": "integer"}, "resolution": {"type": "string", "maxLength": 1000}},
           op_resolve_incident, required=("incident_id", "resolution")))
    add(Op("finish_episode", "End your turn on this event. outcome: resolved (the pipeline flows again), escalated "
           "(waiting on a human: approval or incident), no_action (nothing was wrong). The summary goes to the "
           "operators: what you saw, what you changed (spec versions), what is pending.",
           {"outcome": {"type": "string", "enum": ["resolved", "escalated", "no_action"]},
            "summary": {"type": "string", "maxLength": 3000}},
           op_finish_episode, required=("outcome", "summary"), terminal=True))
    return r
