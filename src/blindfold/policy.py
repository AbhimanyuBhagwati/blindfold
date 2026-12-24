"""Policy engine: which role may call which operation, and which changes need a human.

Every mutating operation is classified before it runs:

  allow    the change tightens or repairs the pipeline (mask a leaking column,
           standardise casing, quarantine bad rows, map a renamed column,
           accept a widening type change ...)
  approve  the change loosens a guarantee or loses data (remove or relax an
           error check, accept new enum values, narrow a type, retire a
           column, stop masking, publish over the quarantine limit, reject a
           batch, roll a dataset back ...). The request is parked as an
           approval with the agent's evidence; nothing changes until a human
           approves it.
  deny     never acceptable for an agent (rewrite or mask a primary key).

Human operators (role ``operator``) are audited but not gated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .catalog import entity as get_entity
from .config import PolicySettings

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}

READ_ONLY = (
    "list_datasets", "describe_dataset", "get_contract", "get_transform_spec", "list_batches", "get_batch",
    "profile_batch", "profile_dataset", "get_metric_history", "get_table_history", "get_source_status",
    "list_incidents", "list_approvals", "dry_run_batch",
)
COMMON = READ_ONLY + ("open_incident", "finish_episode")

ROLES: dict[str, dict[str, Any]] = {
    "schema_steward": {
        "title": "Schema Steward",
        "handles": ["schema.drift"],
        "ops": COMMON + ("update_contract", "update_transform", "retry_batch", "reject_batch"),
    },
    "quality_steward": {
        "title": "Quality Steward",
        "handles": ["quality.failed", "anomaly.detected"],
        "ops": COMMON + ("update_contract", "update_transform", "retry_batch", "release_batch", "reject_batch"),
    },
    "sentinel": {
        "title": "Sentinel",
        "handles": ["publish.failed", "freshness.breached", "pipeline.error"],
        "ops": COMMON + ("republish_marts", "rollback_dataset", "retry_batch", "pause_source", "resume_source",
                         "resolve_incident"),
    },
    "operator": {"title": "Human operator", "handles": [], "ops": "*"},
}

# Rule types that rewrite values; never allowed on a primary-key column.
VALUE_REWRITES = {"mask_pii", "hash_column", "map_values", "fill_null", "regex_replace", "scale", "cast",
                  "parse_timestamp"}


@dataclass
class Decision:
    action: str  # allow | approve | deny
    risk: str
    reasons: list[str] = field(default_factory=list)

    def escalate(self, action: str, risk: str, reason: str) -> None:
        order = {"allow": 0, "approve": 1, "deny": 2}
        if order[action] > order[self.action]:
            self.action = action
        if RISK_ORDER[risk] > RISK_ORDER[self.risk]:
            self.risk = risk
        self.reasons.append(reason)


class Policy:
    def __init__(self, settings: PolicySettings):
        self.settings = settings

    # ---- roles ---------------------------------------------------------------------------
    @staticmethod
    def allowed_ops(role: str) -> tuple[str, ...] | str:
        if role not in ROLES:
            raise KeyError(f"unknown role {role!r}")
        return ROLES[role]["ops"]

    def role_allows(self, role: str, op_name: str) -> bool:
        ops = self.allowed_ops(role)
        return ops == "*" or op_name in ops

    # ---- change classification ------------------------------------------------------------
    def evaluate(self, op_name: str, base_risk: str, args: dict[str, Any], role: str,
                 plan: dict[str, Any] | None) -> Decision:
        d = Decision("allow", base_risk)
        if role == "operator":
            d.reasons.append("human operator")
            return d
        if op_name in self.settings.require_approval:
            d.escalate("approve", "high", f"policy: {op_name} always requires human approval")
        classify = getattr(self, f"_classify_{op_name}", None)
        if classify:
            classify(d, args, plan or {})
        return d

    def _classify_release_batch(self, d: Decision, args: dict, plan: dict) -> None:
        if "quarantine_rate" in (args.get("accept") or []):
            d.escalate("approve", "high", f"publishing over the {self.settings.max_quarantine_rate:.0%} quarantine "
                                          "limit needs a human")
        if "anomalies" in (args.get("accept") or []):
            d.escalate("allow", "medium", "accepting anomalies on a batch that passed all checks")

    def _classify_reject_batch(self, d: Decision, args: dict, plan: dict) -> None:
        d.escalate("approve", "high", "rejecting a batch drops its rows from silver for good")

    def _classify_update_transform(self, d: Decision, args: dict, plan: dict) -> None:
        diff = plan.get("diff") or {}
        pk = set(get_entity(plan["entity"]).primary_key) if plan.get("entity") else set()
        for rule in diff.get("added", []) + [c["new"] for c in diff.get("changed", [])]:
            if rule.get("column") in pk and rule.get("type") in VALUE_REWRITES:
                d.escalate("deny", "high", f"rule {rule['id']} would rewrite primary key column {rule['column']!r}")
            if rule.get("type") == "scale":
                d.escalate("allow", "high", f"rule {rule['id']} rescales {rule.get('column')} by {rule.get('factor')}")
        for rule in diff.get("removed", []):
            kind = rule.get("type")
            if kind in ("mask_pii", "hash_column"):
                d.escalate("approve", "high", f"removing privacy rule {rule['id']}")
            elif kind == "dedupe":
                d.escalate("approve", "medium", f"removing deduplication rule {rule['id']}")
            elif kind == "quarantine_if" or rule.get("on_error") == "quarantine":
                d.escalate("approve", "medium", f"removing {rule['id']} lets rows it quarantined flow into silver")
        for ch in diff.get("changed", []):
            old, new = ch["old"], ch["new"]
            if old.get("type") != new.get("type"):
                if old.get("type") in ("mask_pii", "hash_column", "dedupe", "quarantine_if"):
                    d.escalate("approve", "high", f"rule {ch['id']} changes type {old.get('type')} -> {new.get('type')}")
                continue
            if old.get("type") == "mask_pii" and old.get("method") != new.get("method"):
                strength = {"redact": 0, "hash": 1, "drop": 2}
                if strength.get(new.get("method"), 0) < strength.get(old.get("method"), 0):
                    d.escalate("approve", "high", f"rule {ch['id']} weakens masking {old.get('method')} -> "
                                                  f"{new.get('method')}")
            if old.get("on_error", "quarantine") == "quarantine" and new.get("on_error", "quarantine") == "null":
                d.escalate("approve", "medium", f"rule {ch['id']} would turn failures into silent NULLs")
            if old.get("type") == "quarantine_if" and old.get("when") != new.get("when"):
                d.escalate("allow", "medium", f"rule {ch['id']} changes which rows are quarantined")
        if not d.reasons:
            d.reasons.append("tightening or repairing transform rules")

    def _classify_update_contract(self, d: Decision, args: dict, plan: dict) -> None:
        pk = set(get_entity(plan["entity"]).primary_key) if plan.get("entity") else set()
        cols = plan.get("column_diff") or {}
        for t in cols.get("type_changes", []):
            if t["column"] in pk and not t["widening"]:
                d.escalate("deny", "high", f"narrowing primary key column {t['column']!r}")
            elif t["widening"]:
                d.escalate("allow", "medium", f"widening {t['column']} {t['from']} -> {t['to']}")
            else:
                d.escalate("approve", "high", f"type change {t['column']} {t['from']} -> {t['to']} is not a widening")
        for name in cols.get("retired", []):
            if name in pk:
                d.escalate("deny", "high", f"retiring primary key column {name!r}")
            else:
                d.escalate("approve", "high", f"retiring column {name!r} (NULL from now on)")
        for t in cols.get("tags_removed", []):
            if "pii" in t["tags"]:
                d.escalate("approve", "high", f"removing the pii tag from {t['column']!r}")
        for c in cols.get("added", []):
            d.escalate("allow", "low", f"adding column {c['name']} ({c['type']})")
        for src, target in (cols.get("mappings_added") or {}).items():
            d.escalate("allow", "medium", f"mapping incoming column {src!r} onto {target!r}")
        for name in cols.get("ignored_added", []):
            d.escalate("allow", "low", f"ignoring incoming column {name!r}")

        checks = plan.get("check_diff") or {}
        for c in checks.get("removed", []):
            if c.get("severity", "error") == "error":
                d.escalate("approve", "high", f"removing error check {c['id']}")
        for c in checks.get("added", []):
            d.escalate("allow", "low", f"adding check {c['id']}")
        for ch in checks.get("changed", []):
            reasons = _loosening(ch["old"], ch["new"])
            for reason in reasons:
                d.escalate("approve", "high", f"check {ch['id']}: {reason}")
            if not reasons:
                d.escalate("allow", "low", f"tightening check {ch['id']}")
        if not d.reasons:
            d.reasons.append("no guarantees loosened")


def _loosening(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Ways in which `new` accepts data that `old` would have failed."""
    out = []
    if old.get("type") != new.get("type"):
        return [f"type {old.get('type')} -> {new.get('type')}"]
    if old.get("severity", "error") == "error" and new.get("severity", "error") == "warn":
        out.append("severity error -> warn")
    if float(new.get("mostly", 1.0)) < float(old.get("mostly", 1.0)):
        out.append(f"mostly {old.get('mostly', 1.0)} -> {new.get('mostly')}")
    if (old.get("column"), old.get("columns")) != (new.get("column"), new.get("columns")):
        out.append("moved to other column(s)")
    if old.get("type") == "accepted_values":
        added = [v for v in new.get("values", []) if v not in old.get("values", [])]
        if added:
            out.append(f"accepts new values {added}")
    if old.get("type") == "range":
        if old.get("min") is not None and (new.get("min") is None or new["min"] < old["min"]):
            out.append(f"min {old.get('min')} -> {new.get('min')}")
        if old.get("max") is not None and (new.get("max") is None or new["max"] > old["max"]):
            out.append(f"max {old.get('max')} -> {new.get('max')}")
    if old.get("type") == "regex" and old.get("pattern") != new.get("pattern"):
        out.append("regex pattern changed")
    return out
