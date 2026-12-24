"""Change sets (specs.py) and the policy that decides allow / approve / deny on them."""

from __future__ import annotations

import pytest

from blindfold.config import PolicySettings
from blindfold.policy import Policy
from blindfold.specs import (SpecError, apply_check_changes, apply_rule_changes, apply_schema_changes, body_hash,
                             diff_columns, diff_items, validate_pair)

POLICY = Policy(PolicySettings())


def transform_plan(entity, old, new):
    return {"entity": entity, "diff": diff_items(old["rules"], new["rules"])}


def contract_plan(entity, old, new):
    return {"entity": entity, "column_diff": diff_columns(old, new), "check_diff": diff_items(old["checks"],
                                                                                            new["checks"])}


def decide(op, plan, role="quality_steward", args=None):
    return POLICY.evaluate(op, "medium", args or {}, role, plan)


# ---------------------------------------------------------------- specs
def test_body_hash_ignores_version_but_not_content(transform):
    spec = transform("orders")
    assert body_hash(dict(spec, version=1)) == body_hash(dict(spec, version=9))
    changed = apply_rule_changes(spec, {"upsert": [{"type": "trim", "column": "status"}]})
    assert body_hash(changed) != body_hash(spec)


def test_rule_upsert_replace_position_and_remove(transform):
    spec = transform("orders")
    new = apply_rule_changes(spec, {"upsert": [{"type": "lowercase", "column": "status", "before": "dedupe_orders"}]})
    ids = [r["id"] for r in new["rules"]]
    assert ids.index("dedupe_orders") == ids.index(new["rules"][ids.index("dedupe_orders") - 1]["id"]) + 1
    added = new["rules"][ids.index("dedupe_orders") - 1]
    assert added["type"] == "lowercase" and "before" not in added
    replaced = apply_rule_changes(new, {"upsert": [{"id": "trim_sku", "type": "uppercase", "column": "sku"}]})
    assert [r["id"] for r in replaced["rules"]] == ids and replaced["rules"][0]["type"] == "uppercase"
    removed = apply_rule_changes(spec, {"remove": ["uppercase_currency"]})
    assert "uppercase_currency" not in [r["id"] for r in removed["rules"]]
    assert spec == transform("orders")  # inputs are never mutated
    with pytest.raises(SpecError):
        apply_rule_changes(spec, {"remove": ["nope"]})
    with pytest.raises(SpecError):
        apply_rule_changes(spec, {"upsert": [{"type": "no_such_rule"}]})


def test_schema_changes(contract):
    c = contract("customers")
    new = apply_schema_changes(c, {"add_columns": [{"name": "loyalty_tier", "type": "string"}],
                                   "map_columns": [{"source": "mail", "target": "email"}],
                                   "ignore_columns": ["debug_flag"], "retire_columns": ["phone"]})
    d = diff_columns(c, new)
    assert [a["name"] for a in d["added"]] == ["loyalty_tier"]
    assert d["mappings_added"] == {"mail": "email"} and d["ignored_added"] == ["debug_flag"]
    assert d["retired"] == ["phone"]
    with pytest.raises(SpecError):
        apply_schema_changes(c, {"add_columns": [{"name": "email", "type": "string"}]})
    with pytest.raises(SpecError):
        apply_schema_changes(c, {"ignore_columns": ["email"]})
    # a rename keeps its contract column: mapping onto a column while retiring it contradicts itself
    with pytest.raises(SpecError, match="retired"):
        apply_schema_changes(c, {"map_columns": [{"source": "mail", "target": "email"}], "retire_columns": ["email"]})
    with pytest.raises(SpecError, match="retired"):
        apply_schema_changes(new, {"map_columns": [{"source": "tel", "target": "phone"}]})


def test_validate_pair_catches_checks_on_missing_columns(contract, transform):
    c, t = contract("orders"), transform("orders")
    assert "total_amount" in validate_pair(c, t)
    dropping = apply_rule_changes(t, {"upsert": [{"type": "mask_pii", "column": "notes", "method": "drop"}]})
    with pytest.raises(SpecError, match="notes_without_pii"):
        validate_pair(c, dropping)


# ---------------------------------------------------------------- policy
def test_roles_limit_operations():
    assert POLICY.role_allows("sentinel", "republish_marts")
    assert not POLICY.role_allows("schema_steward", "rollback_dataset")
    assert not POLICY.role_allows("quality_steward", "pause_source")
    assert POLICY.role_allows("operator", "rollback_dataset")


def test_transform_policy(transform):
    t = transform("orders")
    scale = apply_rule_changes(t, {"upsert": [{"type": "scale", "column": "total_amount", "factor": 0.01}]})
    d = decide("update_transform", transform_plan("orders", t, scale))
    assert d.action == "allow" and d.risk == "high"
    pk_rewrite = apply_rule_changes(t, {"upsert": [{"type": "scale", "column": "order_id", "factor": 2}]})
    assert decide("update_transform", transform_plan("orders", t, pk_rewrite)).action == "deny"
    no_dedupe = apply_rule_changes(t, {"remove": ["dedupe_orders"]})
    assert decide("update_transform", transform_plan("orders", t, no_dedupe)).action == "approve"

    masked = apply_rule_changes(t, {"upsert": [{"id": "mask_notes", "type": "mask_pii", "column": "notes",
                                                "method": "hash"}]})
    weaker = apply_rule_changes(masked, {"upsert": [{"id": "mask_notes", "type": "mask_pii", "column": "notes",
                                                     "method": "redact"}]})
    assert decide("update_transform", transform_plan("orders", masked, weaker)).action == "approve"
    unmasked = apply_rule_changes(masked, {"remove": ["mask_notes"]})
    assert decide("update_transform", transform_plan("orders", masked, unmasked)).action == "approve"


def test_contract_policy(contract):
    c = contract("orders")
    widen = apply_schema_changes(c, {"change_types": [{"column": "quantity", "type": "double"}]})
    assert decide("update_contract", contract_plan("orders", c, widen), "schema_steward").action == "allow"
    narrow_pk = apply_schema_changes(c, {"change_types": [{"column": "order_id", "type": "int"}]})
    assert decide("update_contract", contract_plan("orders", c, narrow_pk), "schema_steward").action == "deny"
    new_col = apply_schema_changes(c, {"add_columns": [{"name": "coupon", "type": "string"}]})
    assert decide("update_contract", contract_plan("orders", c, new_col), "schema_steward").action == "allow"

    status = next(ch for ch in c["checks"] if ch["id"] == "status_values")
    looser = apply_check_changes(c, {"upsert": [dict(status, values=status["values"] + ["refunded"])]})
    d = decide("update_contract", contract_plan("orders", c, looser))
    assert d.action == "approve" and any("refunded" in r for r in d.reasons)
    tighter = apply_check_changes(c, {"upsert": [dict(status, values=status["values"][:-1])]})
    assert decide("update_contract", contract_plan("orders", c, tighter)).action == "allow"
    dropped = apply_check_changes(c, {"remove": ["notes_without_pii"]})
    assert decide("update_contract", contract_plan("orders", c, dropped)).action == "approve"


def test_batch_decisions_and_configured_approvals():
    assert decide("release_batch", None, args={"batch_id": "b", "accept": ["quarantine_rate"]}).action == "approve"
    assert decide("release_batch", None, args={"batch_id": "b", "accept": ["anomalies"]}).action == "allow"
    assert decide("reject_batch", None, args={"batch_id": "b"}).action == "approve"
    assert decide("rollback_dataset", None, "sentinel", {"dataset": "silver.orders"}).action == "approve"
    assert decide("rollback_dataset", None, "operator", {"dataset": "silver.orders"}).action == "allow"
