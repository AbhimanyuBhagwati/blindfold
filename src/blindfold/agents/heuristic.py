"""The offline agent: rule-based playbooks with the same blindfold.

It plays the same roles as the Claude agent, through the same registry (role
checks, dry-run evidence, policy, guard, audit), and it only uses what the
operations return. It exists so the platform runs end to end without an API
key, and as a baseline to compare the Claude agent against. Its reasoning is
written to the transcript as "thought" entries.
"""

from __future__ import annotations

import math
from typing import Any

from ..ops import OpContext, OpResult, Registry
from ..util import now_iso
from .base import EpisodeOutcome

HELD = ("held_schema", "held_quality", "held_anomaly")


class _Stop(Exception):
    def __init__(self, outcome: str, summary: str):
        super().__init__(summary)
        self.outcome, self.summary = outcome, summary


class HeuristicAgent:
    engine = "heuristic"
    model = None

    def __init__(self, registry: Registry):
        self.r = registry
        self.ctx: OpContext | None = None
        self.thoughts: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ plumbing
    def run(self, ctx: OpContext, event: dict[str, Any], context: dict[str, Any]) -> EpisodeOutcome:
        self.ctx, self.thoughts, self.context = ctx, [], context
        handler = {
            "schema.drift": self.on_schema_drift,
            "quality.failed": self.on_quality_failed,
            "anomaly.detected": self.on_anomaly,
            "publish.failed": self.on_publish_failed,
            "freshness.breached": self.on_freshness,
            "pipeline.error": self.on_pipeline_error,
        }.get(event["type"])
        try:
            if handler is None:
                raise _Stop("no_action", f"no playbook for {event['type']}")
            outcome, summary = handler(event)
        except _Stop as stop:
            outcome, summary = stop.outcome, stop.summary
        if ctx.finished is None:
            self.call("finish_episode", outcome=outcome, summary=summary)
        transcript = [{"type": "event", "text": f"{event['type']} {event.get('entity') or ''}".strip(),
                       "payload": event["payload"], "ts": now_iso()}]
        thoughts = iter(self.thoughts)
        pending = next(thoughts, None)
        for i, step in enumerate(ctx.trace):
            while pending is not None and pending["before_call"] <= i:
                transcript.append({"type": "thought", "text": pending["text"]})
                pending = next(thoughts, None)
            transcript.append({"type": "tool_use", "name": step["op"], "input": step["args"]})
            transcript.append({"type": "tool_result", "name": step["op"], "status": step["status"],
                               "content": step["result"]})
        while pending is not None:
            transcript.append({"type": "thought", "text": pending["text"]})
            pending = next(thoughts, None)
        transcript.append({"type": "end", "status": ctx.finished["outcome"], "text": ctx.finished["summary"]})
        return EpisodeOutcome(ctx.finished["outcome"], ctx.finished["summary"], transcript,
                              {"turns": 0, "cost_usd": 0.0})

    def think(self, text: str) -> None:
        self.thoughts.append({"before_call": len(self.ctx.trace), "text": text})

    def call(self, op: str, **args: Any) -> OpResult:
        return self.r.call(self.ctx, op, {k: v for k, v in args.items() if v not in (None, {}, [])})

    def ok(self, op: str, **args: Any) -> dict[str, Any]:
        res = self.call(op, **args)
        if res.is_error:
            raise _Stop("escalated", self._incident(
                "high", "pipeline", self.ctx.event.get("entity"),
                f"{self.ctx.role} could not complete {op}", f"{op} failed: {res.content.get('error')}"))
        return res.content

    def _incident(self, severity: str, kind: str, entity: str | None, title: str, details: str,
                  actions: list[str] | None = None) -> str:
        res = self.call("open_incident", severity=severity, kind=kind, entity=entity, title=title[:160],
                        details=details[:4000], recommended_actions=actions)
        iid = res.content.get("incident_id") if not res.is_error else None
        self.last_incident = iid
        return f"{title} (incident #{iid})" if iid else title

    # ------------------------------------------------------------------ schema steward
    def on_schema_drift(self, ev: dict[str, Any]) -> tuple[str, str]:
        entity, batch_id = ev["entity"], ev["payload"]["batch_id"]
        batch = self.ok("get_batch", batch_id=batch_id)
        if batch["status"] != "held_schema":
            return "no_action", f"batch {batch_id} is {batch['status']}; nothing to do"
        diff = batch["details"].get("schema_diff") or ev["payload"]
        changes: dict[str, list] = {}
        rules: list[dict[str, Any]] = []
        notes: list[str] = []
        used_from, used_to = set(), set()
        for rc in diff.get("rename_candidates", []):
            if rc["from"] in used_from or rc["to"] in used_to:
                continue
            used_from.add(rc["from"])
            used_to.add(rc["to"])
            changes.setdefault("map_columns", []).append({"source": rc["to"], "target": rc["from"]})
            notes.append(f"{rc['from']} arrives as {rc['to']} (same type {rc['type']}): mapped")
        added = [a for a in diff.get("added", []) if a["name"] not in used_to]
        removed = [r for r in diff.get("removed", []) if r["name"] not in used_from]
        if used_from:
            self.think(f"Rename candidates {sorted(used_from)} -> {sorted(used_to)}: one column vanished and one "
                       "of the same type appeared, so map the new name onto the contract column.")
        if added:
            prof = self.ok("profile_batch", batch_id=batch_id, columns=[a["name"] for a in added])
            for a in added:
                col = prof["columns"].get(a["name"], {})
                pats = col.get("patterns") or {}
                looks_pii = bool(col.get("pii_suspected") or pats.get("email", 0) > 0.3 or pats.get("phone", 0) > 0.3)
                entry = {"name": a["name"], "type": a["type"]}
                if looks_pii:
                    entry["tags"] = ["pii"]
                    rules.append({"id": f"hash_{a['name']}", "type": "mask_pii", "column": a["name"],
                                  "method": "hash"})
                    notes.append(f"new column {a['name']} looks like personal data: added as pii and hashed")
                else:
                    shape = f"{len(col['domain'])} distinct values" if col.get("domain") else \
                        f"{col.get('distinct')} distinct values"
                    notes.append(f"new column {a['name']} ({a['type']}, {shape}, "
                                 f"{col.get('null_pct', 0):.0%} null): added to the contract")
                changes.setdefault("add_columns", []).append(entry)
            self.think("New columns profiled: " + "; ".join(notes[-len(added):]))
        for t in diff.get("type_changed", []):
            changes.setdefault("change_types", []).append({"column": t["column"], "type": t["to"]})
            notes.append(f"{t['column']} {t['from']} -> {t['to']} ({'widening' if t.get('widening') else 'NOT a widening'})")
        if removed:
            changes.setdefault("retire_columns", []).extend(r["name"] for r in removed)
            notes.append(f"source stopped sending {[r['name'] for r in removed]}: proposing to retire them")

        dry = self.ok("dry_run_batch", batch_id=batch_id, schema_changes=changes,
                      transform_changes={"upsert": rules} if rules else None)
        if dry.get("schema_drift_remaining"):
            raise _Stop("escalated", self._incident(
                "medium", "schema", entity, f"{entity}: schema drift the steward cannot map",
                f"Batch {batch_id}. Remaining drift after proposed changes: {dry['schema_drift_remaining']}"))
        reason = "Source schema changed: " + "; ".join(notes)
        res = self.call("update_contract", entity=entity, schema_changes=changes, reason=reason[:600])
        if res.status == "pending_approval":
            return "escalated", (f"{entity}: {'; '.join(notes)}. Contract change needs a human: approval "
                                 f"#{res.content['approval_id']} ({'; '.join(res.content['why'])}). Batch {batch_id} "
                                 "stays held until then.")
        if res.is_error:
            raise _Stop("escalated", self._incident("medium", "schema", entity, f"{entity}: contract update failed",
                                                    str(res.content)))
        version = res.content["contract_version"]
        if rules:
            tr = self.ok("update_transform", entity=entity, transform_changes={"upsert": rules},
                         reason="Hash the new personal-data column before it reaches silver")
            notes.append(f"transform v{tr['transform_version']}")
        retry = self.ok("retry_batch", batch_id=batch_id, reason=f"contract v{version} matches the delivered schema")
        status = retry["status"]
        summary = f"{entity}: {'; '.join(notes)}. Contract v{version}. Batch {batch_id} -> {status}"
        if status in HELD:
            summary += " (handed over: the batch now fails a later stage, which raises its own event)"
        return "resolved", summary + "."

    # ------------------------------------------------------------------ quality steward
    def on_quality_failed(self, ev: dict[str, Any]) -> tuple[str, str]:
        entity, batch_id = ev["entity"], ev["payload"]["batch_id"]
        batch = self.ok("get_batch", batch_id=batch_id)
        if batch["status"] not in HELD:
            return "no_action", f"batch {batch_id} is {batch['status']}; nothing to do"
        audit = batch["details"].get("audit") or {}
        if audit.get("transform_error"):
            raise _Stop("escalated", self._incident(
                "high", "quality", entity, f"{entity}: transform fails on batch {batch_id}", audit["transform_error"],
                ["Check the latest transform spec change for this entity", "Roll the spec back or fix the rule"]))
        failed_ids = set(audit.get("failed_checks") or [])
        failed = [c for c in audit.get("checks", []) if c["id"] in failed_ids]
        contract = self.ok("get_contract", entity=entity)["contract"]
        spec = self.ok("get_transform_spec", entity=entity)["transform"]
        checks_by_id = {c["id"]: c for c in contract["checks"]}
        rules_by_id = {r["id"]: r for r in spec["rules"]}
        rules: list[dict[str, Any]] = []
        check_up: list[dict[str, Any]] = []
        notes: list[str] = []
        unresolved: list[str] = []
        deliberate: list[str] = []
        history: dict[str, Any] | None = None

        for c in failed:
            kind, col = c["type"], c.get("column")
            det = c.get("details") or {}
            if kind == "accepted_values":
                accepted = checks_by_id[c["id"]]["values"]
                lookup = {str(v).strip().lower(): v for v in accepted}
                unexpected = det.get("unexpected_values") or {}
                by_case = {u: lookup[str(u).strip().lower()] for u in unexpected if str(u).strip().lower() in lookup}
                unknown = sorted({str(u).strip().lower() for u in unexpected if str(u).strip().lower() not in lookup})
                if by_case:
                    if all(str(v) == str(v).lower() for v in accepted):
                        rules += [{"id": f"trim_{col}", "type": "trim", "column": col},
                                  {"id": f"lowercase_{col}", "type": "lowercase", "column": col}]
                    elif all(str(v) == str(v).upper() for v in accepted):
                        rules += [{"id": f"trim_{col}", "type": "trim", "column": col},
                                  {"id": f"uppercase_{col}", "type": "uppercase", "column": col}]
                    else:
                        rules.append({"id": f"standardise_{col}", "type": "map_values", "column": col,
                                      "mapping": by_case})
                    notes.append(f"{col}: {sorted(by_case)} are spelling/casing variants of accepted values -> "
                                 "standardise")
                if unknown:
                    check_up.append(dict(checks_by_id[c["id"]], values=list(accepted) + unknown))
                    notes.append(f"{col}: {unknown} are new business values -> propose accepting them (human decides)")
                self.think(f"Check {c['id']} failed on {c['failing']} rows. Unexpected values {unexpected}: "
                           f"{len(by_case)} are variants of accepted ones, {len(unknown)} are new.")
            elif kind == "range":
                bound = checks_by_id[c["id"]]
                if history is None:
                    history = self.ok("get_metric_history", entity=entity)
                base = history["baseline_median"].get(f"mean.{col}")
                observed = det.get("observed_mean")
                factor = _unit_factor(observed, base) if c["failing_pct"] > 0.5 else None
                if factor:
                    rules.append({"id": f"rescale_{col}", "type": "scale", "column": col, "factor": factor})
                    notes.append(f"{col}: mean {observed:.2f} vs baseline {base:.2f} (x{observed / base:.0f}) -> "
                                 f"unit change, rescale by {factor}")
                    self.think(f"{c['failing_pct']:.0%} of {col} is out of range and the mean moved by a power of "
                               f"ten ({observed:.2f} vs {base:.2f}): the source switched units.")
                elif c["failing_pct"] <= 0.1:
                    preds = []
                    if bound.get("min") is not None:
                        preds.append({"column": col, "op": "lt", "value": bound["min"]})
                    if bound.get("max") is not None:
                        preds.append({"column": col, "op": "gt", "value": bound["max"]})
                    rules.append({"id": f"quarantine_{col}_out_of_range", "type": "quarantine_if",
                                  "when": preds[0] if len(preds) == 1 else {"any": preds},
                                  "label": f"{col} outside [{bound.get('min')}, {bound.get('max')}]"})
                    notes.append(f"{col}: {c['failing']} rows outside [{bound.get('min')}, {bound.get('max')}] "
                                 f"(observed min {det.get('observed_min')}) -> quarantine them")
                else:
                    unresolved.append(f"{c['id']}: {c['failing_pct']:.0%} out of range, no clean unit factor "
                                      f"(observed mean {observed}, baseline {base})")
            elif kind == "no_pii":
                rules.append({"id": f"redact_{col}", "type": "mask_pii", "column": col, "method": "redact"})
                notes.append(f"{col}: {det.get('rows_with_email', 0)} rows with emails and "
                             f"{det.get('rows_with_phone', 0)} with phone numbers -> redact")
            elif kind == "unique":
                keys = col if isinstance(col, list) else [col]
                src = self.ok("describe_dataset", dataset=f"source.{entity}")
                order_by = src.get("order_by") or next(
                    (c2["name"] for c2 in contract["columns"] if c2["type"] == "timestamp"), keys[0])
                rules.append({"id": f"dedupe_{entity}", "type": "dedupe", "keys": keys, "order_by": order_by})
                notes.append(f"{'/'.join(keys)}: {det.get('duplicate_keys')} duplicated keys -> dedupe, newest by "
                             f"{order_by}")
            elif kind == "not_null":
                rules.append({"id": f"quarantine_missing_{col}", "type": "quarantine_if",
                              "when": {"column": col, "op": "is_null"}, "label": f"{col} missing"})
                notes.append(f"{col}: {c['failing_pct']:.0%} missing -> quarantine those rows")
            elif kind == "max_quarantine_rate":
                for rule_id, count in (det.get("by_rule") or {}).items():
                    if (rules_by_id.get(rule_id) or {}).get("type") == "quarantine_if":
                        deliberate.append(f"{rule_id} ({count} rows)")  # quarantining is that rule's job
                        continue
                    fix = self._fix_quarantining_rule(batch_id, rules_by_id.get(rule_id), count)
                    if fix:
                        rules.append(fix[0])
                        notes.append(fix[1])
                    else:
                        unresolved.append(f"rule {rule_id} quarantined {count} rows and I cannot tell why")
            else:
                unresolved.append(f"{c['id']} ({kind}) failed")

        if not rules and not check_up and deliberate and not unresolved and failed_ids == {"batch_quarantine_rate"}:
            self.think(f"Only the quarantine rate fails, and the rows were diverted by deliberate quarantine_if "
                       f"rules ({', '.join(deliberate)}). The transform works as designed; whether the rest of the "
                       "batch should publish is a human call.")
            rate = ev["payload"].get("quarantine_rate") or audit.get("quarantine_rate") or 0.0
            return self._release_over_limit(entity, batch_id, rate,
                                            [f"{', '.join(deliberate)} quarantined {rate:.0%} of the batch"], [])
        if not rules and not check_up:
            raise _Stop("escalated", self._incident(
                "high", "quality", entity, f"{entity}: batch {batch_id} fails checks I cannot fix",
                "Unresolved: " + "; ".join(unresolved or [str(failed_ids)])))

        dry = self.ok("dry_run_batch", batch_id=batch_id,
                      transform_changes={"upsert": rules} if rules else None,
                      check_changes={"upsert": check_up} if check_up else None)
        still = {c["id"] for c in dry.get("failed_checks") or []}
        self.think(f"Dry run of {len(rules)} rule change(s) and {len(check_up)} check change(s): would_publish="
                   f"{dry['would_publish']}, still failing {sorted(still) or 'nothing'}, quarantined "
                   f"{dry.get('transform', {}).get('rows_quarantined')} of {dry.get('transform', {}).get('rows_in')}.")
        new_failures = still - failed_ids - {"batch_quarantine_rate"}
        if dry.get("transform_error") or new_failures or (still and still == failed_ids):
            raise _Stop("escalated", self._incident(
                "high", "quality", entity, f"{entity}: proposed fix does not work for batch {batch_id}",
                f"Tried: {'; '.join(notes)}. Dry run: {dry}"))

        summary_parts = list(notes)
        pending: list[str] = []
        if rules:
            res = self.call("update_transform", entity=entity, transform_changes={"upsert": rules},
                            reason=("; ".join(notes))[:600])
            if res.status == "pending_approval":
                pending.append(f"approval #{res.content['approval_id']} (transform)")
            elif res.is_error:
                raise _Stop("escalated", self._incident("high", "quality", entity, f"{entity}: transform update "
                                                        "rejected", str(res.content)))
            else:
                summary_parts.append(f"transform v{res.content['transform_version']}")
        if check_up:
            res = self.call("update_contract", entity=entity, check_changes={"upsert": check_up},
                            reason=("Accept new values seen in batch " + batch_id + ": " +
                                    "; ".join(n for n in notes if "new business values" in n))[:600])
            if res.status == "pending_approval":
                pending.append(f"approval #{res.content['approval_id']} (contract: {'; '.join(res.content['why'])})")
            elif res.is_error:
                raise _Stop("escalated", self._incident("high", "quality", entity, f"{entity}: contract update "
                                                        "rejected", str(res.content)))
            else:
                summary_parts.append(f"contract v{res.content['contract_version']}")

        if pending:
            return "escalated", (f"{entity}: {'; '.join(summary_parts)}. Waiting for a human on {', '.join(pending)}; "
                                 f"batch {batch_id} stays held and is re-run automatically once approved.")
        if dry["would_publish"]:
            retry = self.ok("retry_batch", batch_id=batch_id, reason="Fix dry-run clean: " + "; ".join(notes)[:500])
            return self._after_retry(entity, batch_id, retry, summary_parts)
        if still == {"batch_quarantine_rate"}:
            return self._release_over_limit(entity, batch_id, dry["transform"]["quarantine_rate"], notes,
                                            summary_parts)
        raise _Stop("escalated", self._incident("high", "quality", entity, f"{entity}: batch {batch_id} still fails",
                                                f"Applied {'; '.join(summary_parts)}; still failing {sorted(still)}"))

    def _release_over_limit(self, entity: str, batch_id: str, rate: float, notes: list[str],
                            summary_parts: list[str]) -> tuple[str, str]:
        """Every check passes except the quarantine-rate guard: park a release for a human, plus an incident."""
        rel = self.call("release_batch", batch_id=batch_id, accept=["quarantine_rate"],
                        reason=f"All checks pass once {rate:.0%} of rows are quarantined; that is over the limit, "
                               "so publishing the rest needs a human")
        approval = rel.content.get("approval_id") if rel.status == "pending_approval" else None
        incident = self._incident(
            "medium", "quality", entity, f"{entity}: {rate:.0%} of batch {batch_id} quarantined",
            "; ".join(notes) + f". The rows are kept in quarantine.{entity}. "
            + (f"Approval #{approval} would publish the remaining rows." if approval else ""),
            [f"Ask the {entity} source owner why so many rows are affected",
             "Approve the release if the remaining rows should flow now"])
        done = "; ".join(summary_parts or notes)
        if approval:
            return "escalated", (f"{entity}: {done}. Release over the quarantine limit waits for approval "
                                 f"#{approval}; {incident}.")
        return "escalated", f"{entity}: {done}. {incident}."

    def _fix_quarantining_rule(self, batch_id: str, rule: dict[str, Any] | None,
                               count: int) -> tuple[dict[str, Any], str] | None:
        if rule is None or rule["type"] not in ("parse_timestamp", "cast"):
            return None
        col = rule["column"]
        prof = self.ok("profile_batch", batch_id=batch_id, columns=[col])["columns"].get(col, {})
        pats = prof.get("patterns") or {}
        if rule["type"] == "parse_timestamp" and pats.get("slash_date", 0) > 0.5:
            ev = prof.get("slash_date_evidence") or {}
            if ev.get("first_part_gt_12", 0) and not ev.get("second_part_gt_12", 0):
                date_fmt, order = "%d/%m/%Y", "day-first"
                self.think(f"{col}: {pats['slash_date']:.0%} of values are slash dates and "
                           f"{ev['first_part_gt_12']} have a first part above 12, so they are day-first.")
            elif ev.get("second_part_gt_12", 0) and not ev.get("first_part_gt_12", 0):
                date_fmt, order = "%m/%d/%Y", "month-first"
                self.think(f"{col}: {pats['slash_date']:.0%} of values are slash dates and "
                           f"{ev['second_part_gt_12']} have a second part above 12, so they are month-first.")
            else:
                pick = _closest_reading(ev, self.context.get("sim_now"))
                if pick is None:
                    return None  # genuinely ambiguous: a human has to say which
                date_fmt, order = pick
                self.think(f"{col}: no part exceeds 12, so the counts cannot decide. Read day-first the dates span "
                           f"{ev.get('read_day_first')}; month-first {ev.get('read_month_first')}. Only the "
                           f"{order} reading is near the current time ({self.context.get('sim_now')}).")
            new = [date_fmt + " %H:%M:%S", date_fmt + " %H:%M"] if ev.get("has_time") else [date_fmt]
            formats = list(rule["formats"]) + [f for f in new if f not in rule["formats"]]
            return dict(rule, formats=formats), f"{col}: {count} rows now arrive as {order} slash dates -> " \
                                                f"parse_timestamp also accepts {new}"
        if rule["type"] == "cast" and pats.get("currency_amount", 0) > 0.5:
            fix = {"id": f"strip_currency_{col}", "type": "regex_replace", "column": col,
                   "pattern": r"^[$€£]\s?", "replacement": "", "before": rule["id"]}
            return fix, f"{col}: values carry a currency symbol -> strip it before the cast"
        return None

    def _after_retry(self, entity: str, batch_id: str, retry: dict[str, Any], parts: list[str]) -> tuple[str, str]:
        status = retry["status"]
        if status == "published":
            drained = retry.get("queue") or []
            tail = f"; {len(drained)} queued batch(es) drained" if drained else ""
            return "resolved", (f"{entity}: {'; '.join(parts)}. Batch {batch_id} published "
                                f"(+{retry.get('inserted', 0)} / ~{retry.get('updated', 0)}, "
                                f"{retry.get('quarantined', 0)} quarantined){tail}.")
        if status == "held_anomaly":
            return self._release_anomaly(entity, batch_id, retry.get("anomalies") or [], parts)
        raise _Stop("escalated", self._incident("high", "quality", entity, f"{entity}: batch {batch_id} still {status}",
                                                f"After {'; '.join(parts)}: {retry}"))

    # ------------------------------------------------------------------ anomalies
    def on_anomaly(self, ev: dict[str, Any]) -> tuple[str, str]:
        entity, batch_id = ev["entity"], ev["payload"]["batch_id"]
        batch = self.ok("get_batch", batch_id=batch_id)
        if batch["status"] != "held_anomaly":
            return "no_action", f"batch {batch_id} is {batch['status']}; nothing to do"
        anomalies = ev["payload"].get("anomalies") or []
        for a in anomalies:
            if a["kind"] == "mean_shift" and a.get("baseline_median"):
                col = a["metric"].split(".", 1)[1]
                factor = _unit_factor(a["value"], a["baseline_median"])
                if factor:
                    rule = {"id": f"rescale_{col}", "type": "scale", "column": col, "factor": factor}
                    dry = self.ok("dry_run_batch", batch_id=batch_id, transform_changes={"upsert": [rule]})
                    if dry["would_publish"]:
                        note = f"{col}: mean moved x{a['value'] / a['baseline_median']:.0f} -> rescale by {factor}"
                        tr = self.ok("update_transform", entity=entity, transform_changes={"upsert": [rule]},
                                     reason=note)
                        retry = self.ok("retry_batch", batch_id=batch_id, reason=note)
                        return self._after_retry(entity, batch_id, retry,
                                                 [note, f"transform v{tr['transform_version']}"])
        return self._release_anomaly(entity, batch_id, anomalies, [])

    def _release_anomaly(self, entity: str, batch_id: str, anomalies: list[dict[str, Any]],
                         parts: list[str]) -> tuple[str, str]:
        desc = "; ".join(f"{a['kind']} on {a['metric']}: {a['value']} vs baseline {a.get('baseline_median')}"
                         for a in anomalies)
        self.think(f"Batch passed every check; only its metrics are unusual ({desc}). Valid data should flow, and the "
                   "source owner should confirm what happened.")
        rel = self.ok("release_batch", batch_id=batch_id, accept=["anomalies"],
                      reason=f"All checks passed; anomalies are unusual but valid data: {desc}"[:600])
        owner = self.ok("describe_dataset", dataset=f"source.{entity}").get("owner")
        incident = self._incident("medium", "anomaly", entity, f"{entity}: {anomalies[0]['kind'] if anomalies else 'anomaly'}"
                                  f" in batch {batch_id}", f"Released after review. {desc}.",
                                  [f"Confirm with {owner} whether this is a real change or an outage",
                                   "If it was an outage, expect a backfill batch"])
        return "resolved", f"{entity}: {'; '.join(parts + [desc])}. Released ({rel['status']}); {incident}."

    # ------------------------------------------------------------------ sentinel
    def on_publish_failed(self, ev: dict[str, Any]) -> tuple[str, str]:
        p = ev["payload"]
        mart = p["mart"]
        recon = p.get("reconciliation") or []
        desc = "; ".join(f"{r['name']}: gold {r['gold']} vs silver {r['silver']}" for r in recon if not r["passed"])
        if p.get("kind") == "gold_drift":
            self.think(f"{mart} no longer matches the silver versions of publish #{p.get('publish_id')} ({desc}). "
                       "Nothing in the pipeline wrote it, so it was changed outside: rebuild from silver.")
            res = self.ok("republish_marts", marts=[mart.lower()],
                          reason=f"Gold table diverged from silver outside the pipeline ({desc}); rebuild it")
            ok = all(r["status"] == "published" for r in res["results"])
            incident = self._incident(
                "medium" if ok else "high", "gold", None,
                f"ANALYTICS.MARTS.{mart} was modified outside the pipeline",
                f"Integrity check after publish #{p.get('publish_id')}: {desc}. "
                f"{'Rebuilt from silver.' if ok else 'Rebuild failed: ' + str(res)}",
                ["Find the writer in the Snowflake query history", "Restrict writes on ANALYTICS.MARTS to the pipeline"])
            return ("resolved" if ok else "escalated"), f"{mart}: {desc}. Rebuilt from silver; {incident}."
        incident = self._incident(
            "high", "gold", None, f"{mart}: publish failed reconciliation",
            f"Reconciliation: {desc}. The previous version of the table was restored. Silver versions: "
            f"{p.get('silver_versions')}",
            ["Check the latest transform changes for the entities this mart depends on",
             "Roll silver back if a bad change slipped through"])
        return "escalated", f"{mart}: {desc}; previous gold restored by the pipeline; {incident}."

    def on_freshness(self, ev: dict[str, Any]) -> tuple[str, str]:
        entity, p = ev["entity"], ev["payload"]
        st = self.ok("get_source_status", entity=entity)
        age = p.get("age_hours")
        limit = p.get("max_age_hours")
        held = st.get("held_or_queued_batches") or []
        if st.get("paused"):
            cause = "the source is paused"
            actions = ["Resume the source once its owner confirms it is healthy"]
        elif held:
            first = held[0]
            approvals = [a for a in self.ok("list_approvals")["approvals"] if a.get("entity") == entity
                         or a.get("batch_id") == first["batch_id"]]
            cause = f"batch {first['batch_id']} is {first['status']} ({first.get('hold_reason')})"
            if len(held) > 1:
                cause += f" and {len(held) - 1} more batch(es) are queued behind it"
            actions = ([f"Decide approval #{a['id']} ({a['op']}: {a['why_gated']})" for a in approvals]
                       or ["Review the held batch; nothing has been proposed for it yet"])
        elif st.get("source_error"):
            cause = f"the source cannot be read: {st['source_error']}"
            actions = [f"Check {st['location']}"]
        elif not st.get("has_unextracted_changes"):
            cause = (f"{st['location']} has delivered nothing new since {st.get('high_water')} "
                     f"(owner: {st['owner']})")
            actions = [f"Ask {st['owner']} whether their load job is running"]
        else:
            return "no_action", f"{entity}: new data is waiting to be extracted; the next poll picks it up."
        self.think(f"silver.{entity} is {age}h old (limit {limit}h). Cause: {cause}.")
        self._incident("high" if held else "medium", "freshness", entity,
                       f"silver.{entity} is {age}h stale: {cause}"[:160],
                       f"Freshness limit {limit}h, newest row {p.get('newest')}. Cause: {cause}.", actions)
        ref = f" (incident #{self.last_incident})" if self.last_incident else ""
        return "escalated", f"{entity}: stale for {age}h because {cause}. Next step for a human: {actions[0]}{ref}."

    def on_pipeline_error(self, ev: dict[str, Any]) -> tuple[str, str]:
        entity, p = ev.get("entity"), ev["payload"]
        detail = f"stage {p.get('stage')}: {p.get('error')}"
        if entity:
            st = self.call("get_source_status", entity=entity).content
            detail += f". Source status: {st}"
        incident = self._incident("high", "pipeline", entity, f"pipeline error{' in ' + entity if entity else ''}: "
                                  f"{str(p.get('error'))[:100]}", detail,
                                  ["Check the source platform is up", "Re-run once fixed: the sensors retry each poll"])
        return "escalated", f"{incident}."


def _closest_reading(ev: dict[str, Any], now_iso_: str | None) -> tuple[str, str] | None:
    """Pick the slash-date reading whose dates sit near `now` when the other reading is far off."""
    import datetime as dt

    if not now_iso_:
        return None
    now = dt.datetime.fromisoformat(now_iso_)
    gaps = {}
    for key, fmt, name in (("read_day_first", "%d/%m/%Y", "day-first"), ("read_month_first", "%m/%d/%Y", "month-first")):
        r = ev.get(key) or {}
        if not r.get("max") or r.get("unparseable"):
            continue
        gaps[(fmt, name)] = abs((dt.datetime.fromisoformat(r["max"]) - now).total_seconds()) / 86400
    if len(gaps) == 1:
        return next(iter(gaps))
    if len(gaps) == 2:
        (a, ga), (b, gb) = sorted(gaps.items(), key=lambda kv: kv[1])
        if ga <= 3 and gb >= 30:
            return a
    return None


def _unit_factor(observed: float | None, baseline: float | None) -> float | None:
    """If observed/baseline is close to a power of ten (10..10^4 either way), the factor that undoes it."""
    if not observed or not baseline or observed <= 0 or baseline <= 0:
        return None
    exp = math.log10(observed / baseline)
    k = round(exp)
    if k == 0 or abs(k) > 4 or abs(exp - k) > 0.2:
        return None
    return 10.0 ** -k
