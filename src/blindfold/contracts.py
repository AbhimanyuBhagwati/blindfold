"""Data contracts and transform specs: the living definition of the ETL.

Both are versioned in the control plane (``specs`` table). Agents change the
pipeline by publishing new versions through operations, never by editing data.

* A **contract** describes what a source is expected to deliver (columns, raw
  types, PII tags, column renames, ignored columns) and the quality checks a
  batch must pass before it reaches silver.
* A **transform spec** is the ordered list of cleaning rules that turns a bronze
  batch into silver rows (see ``blindfold.transforms`` for the rule library).
"""

from __future__ import annotations

import copy
from typing import Any

from .control import ControlPlane
from .util import WIDENINGS

EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$"

DEFAULT_CONTRACTS: dict[str, dict[str, Any]] = {
    "customers": {
        "columns": [
            {"name": "customer_id", "type": "bigint", "nullable": False},
            {"name": "email", "type": "string", "tags": ["pii"]},
            {"name": "full_name", "type": "string", "tags": ["pii"]},
            {"name": "phone", "type": "string", "tags": ["pii"]},
            {"name": "country", "type": "string"},
            {"name": "created_at", "type": "timestamp"},
            {"name": "updated_at", "type": "timestamp"},
        ],
        "checks": [
            {"id": "customer_id_not_null", "type": "not_null", "column": "customer_id", "severity": "error"},
            {"id": "customer_id_unique", "type": "unique", "columns": ["customer_id"], "severity": "error"},
            {"id": "email_present", "type": "not_null", "column": "email", "mostly": 0.9, "severity": "error"},
            {"id": "email_format", "type": "regex", "column": "email", "pattern": EMAIL_RE, "mostly": 0.98,
             "severity": "error"},
            {"id": "country_values", "type": "accepted_values", "column": "country",
             "values": ["US", "CA", "GB", "DE", "FR", "IN", "AU", "BR", "JP", "MX"], "severity": "error"},
        ],
        "freshness": {"max_age_hours": 3},
        "anomaly": {"volume": True, "numeric_columns": []},
    },
    "orders": {
        "columns": [
            {"name": "order_id", "type": "bigint", "nullable": False},
            {"name": "customer_id", "type": "bigint"},
            {"name": "sku", "type": "string"},
            {"name": "quantity", "type": "int"},
            {"name": "total_amount", "type": "double"},
            {"name": "currency", "type": "string"},
            {"name": "status", "type": "string"},
            {"name": "notes", "type": "string", "tags": ["free_text"]},
            {"name": "order_ts", "type": "timestamp"},
            {"name": "updated_at", "type": "timestamp"},
        ],
        "checks": [
            {"id": "order_id_not_null", "type": "not_null", "column": "order_id", "severity": "error"},
            {"id": "order_id_unique", "type": "unique", "columns": ["order_id"], "severity": "error"},
            {"id": "customer_id_not_null", "type": "not_null", "column": "customer_id", "severity": "error"},
            {"id": "status_values", "type": "accepted_values", "column": "status",
             "values": ["pending", "paid", "shipped", "cancelled"], "severity": "error"},
            {"id": "amount_range", "type": "range", "column": "total_amount", "min": 0, "max": 5000,
             "severity": "error"},
            {"id": "quantity_range", "type": "range", "column": "quantity", "min": 1, "max": 50, "severity": "error"},
            {"id": "currency_values", "type": "accepted_values", "column": "currency", "values": ["USD"],
             "severity": "error"},
            {"id": "notes_without_pii", "type": "no_pii", "column": "notes", "severity": "error"},
        ],
        "freshness": {"max_age_hours": 3},
        "anomaly": {"volume": True, "numeric_columns": ["total_amount"]},
    },
    "campaign_touches": {
        "columns": [
            {"name": "touch_id", "type": "bigint", "nullable": False},
            {"name": "customer_email", "type": "string", "tags": ["pii"]},
            {"name": "campaign", "type": "string"},
            {"name": "channel", "type": "string"},
            {"name": "touched_at", "type": "timestamp"},
            {"name": "cost", "type": "double"},
            {"name": "loaded_at", "type": "timestamp"},
        ],
        "checks": [
            {"id": "touch_id_not_null", "type": "not_null", "column": "touch_id", "severity": "error"},
            {"id": "touch_id_unique", "type": "unique", "columns": ["touch_id"], "severity": "error"},
            {"id": "channel_values", "type": "accepted_values", "column": "channel",
             "values": ["email", "paid_search", "social", "display", "affiliate"], "severity": "error"},
            {"id": "cost_range", "type": "range", "column": "cost", "min": 0, "max": 50, "severity": "error"},
            {"id": "email_hash_present", "type": "not_null", "column": "customer_email_hash", "mostly": 0.95,
             "severity": "error"},
        ],
        "freshness": {"max_age_hours": 3},
        "anomaly": {"volume": True, "numeric_columns": ["cost"]},
    },
    "web_events": {
        "columns": [
            {"name": "event_id", "type": "string", "nullable": False},
            {"name": "session_id", "type": "string"},
            {"name": "customer_id", "type": "bigint"},
            {"name": "event_type", "type": "string"},
            {"name": "url", "type": "string"},
            {"name": "device", "type": "string"},
            {"name": "event_ts", "type": "timestamp"},
        ],
        "checks": [
            {"id": "event_id_not_null", "type": "not_null", "column": "event_id", "severity": "error"},
            {"id": "event_id_unique", "type": "unique", "columns": ["event_id"], "severity": "error"},
            {"id": "event_type_values", "type": "accepted_values", "column": "event_type",
             "values": ["page_view", "search", "add_to_cart", "checkout", "purchase"], "severity": "error"},
            {"id": "device_values", "type": "accepted_values", "column": "device",
             "values": ["desktop", "mobile", "tablet"], "severity": "error"},
        ],
        "freshness": {"max_age_hours": 3},
        "anomaly": {"volume": True, "numeric_columns": []},
    },
    "products": {
        "columns": [
            {"name": "sku", "type": "string", "nullable": False},
            {"name": "name", "type": "string"},
            {"name": "category", "type": "string"},
            {"name": "price", "type": "string"},
            {"name": "currency", "type": "string"},
            {"name": "supplier", "type": "string"},
            {"name": "listed_at", "type": "string"},
        ],
        "checks": [
            {"id": "sku_not_null", "type": "not_null", "column": "sku", "severity": "error"},
            {"id": "sku_unique", "type": "unique", "columns": ["sku"], "severity": "error"},
            {"id": "price_range", "type": "range", "column": "price", "min": 0.01, "max": 10000, "severity": "error"},
            {"id": "currency_values", "type": "accepted_values", "column": "currency", "values": ["USD"],
             "severity": "error"},
            {"id": "listed_at_present", "type": "not_null", "column": "listed_at", "severity": "error"},
        ],
        "freshness": None,
        "anomaly": {"volume": False, "numeric_columns": []},
    },
}

DEFAULT_TRANSFORMS: dict[str, list[dict[str, Any]]] = {
    "customers": [
        {"id": "trim_email", "type": "trim", "column": "email"},
        {"id": "lowercase_email", "type": "lowercase", "column": "email"},
        {"id": "hash_email", "type": "hash_column", "column": "email", "target": "email_hash"},
        {"id": "trim_full_name", "type": "trim", "column": "full_name"},
        {"id": "uppercase_country", "type": "uppercase", "column": "country"},
        {"id": "dedupe_customers", "type": "dedupe", "keys": ["customer_id"], "order_by": "updated_at"},
    ],
    "orders": [
        {"id": "trim_sku", "type": "trim", "column": "sku"},
        {"id": "uppercase_currency", "type": "uppercase", "column": "currency"},
        {"id": "dedupe_orders", "type": "dedupe", "keys": ["order_id"], "order_by": "updated_at"},
    ],
    "campaign_touches": [
        {"id": "hash_customer_email", "type": "hash_column", "column": "customer_email",
         "target": "customer_email_hash"},
        {"id": "drop_customer_email", "type": "mask_pii", "column": "customer_email", "method": "drop"},
        {"id": "lowercase_channel", "type": "lowercase", "column": "channel"},
        {"id": "trim_campaign", "type": "trim", "column": "campaign"},
        {"id": "dedupe_touches", "type": "dedupe", "keys": ["touch_id"], "order_by": "loaded_at"},
    ],
    "web_events": [
        {"id": "lowercase_device", "type": "lowercase", "column": "device"},
        {"id": "lowercase_event_type", "type": "lowercase", "column": "event_type"},
    ],
    "products": [
        {"id": "trim_sku", "type": "trim", "column": "sku"},
        {"id": "trim_name", "type": "trim", "column": "name"},
        {"id": "lowercase_category", "type": "lowercase", "column": "category"},
        {"id": "cast_price", "type": "cast", "column": "price", "to": "double", "on_error": "quarantine"},
        {"id": "parse_listed_at", "type": "parse_timestamp", "column": "listed_at",
         "formats": ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"], "on_error": "quarantine"},
        {"id": "uppercase_currency", "type": "uppercase", "column": "currency"},
        {"id": "dedupe_products", "type": "dedupe", "keys": ["sku"], "order_by": "listed_at"},
    ],
}


def install_defaults(control: ControlPlane) -> None:
    """Version 1 of every contract and transform spec (idempotent)."""
    for name, contract in DEFAULT_CONTRACTS.items():
        if control.get_spec(name, "contract") is None:
            body = copy.deepcopy(contract)
            body.update(entity=name, column_mappings={}, ignored_columns=[])
            control.put_spec(name, "contract", body, author="bootstrap", reason="initial contract")
        if control.get_spec(name, "transform") is None:
            control.put_spec(name, "transform", {"entity": name, "rules": copy.deepcopy(DEFAULT_TRANSFORMS[name])},
                             author="bootstrap", reason="initial transform spec")


def get_contract(control: ControlPlane, entity: str) -> dict[str, Any]:
    contract = control.get_spec(entity, "contract")
    if contract is None:
        raise KeyError(f"no contract for {entity!r}; run `blindfold up` first")
    return contract


def get_transform(control: ControlPlane, entity: str) -> dict[str, Any]:
    spec = control.get_spec(entity, "transform")
    if spec is None:
        raise KeyError(f"no transform spec for {entity!r}; run `blindfold up` first")
    return spec


def active_columns(contract: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in contract["columns"] if not c.get("deprecated")]


def pii_columns(contract: dict[str, Any]) -> set[str]:
    return {c["name"] for c in contract["columns"] if "pii" in (c.get("tags") or [])}


def schema_diff(contract: dict[str, Any], batch_schema: list[dict[str, str]]) -> dict[str, Any]:
    """Compare a staged batch's (lower-cased) schema with the contract.

    Renamed source columns (``column_mappings``) are applied first; ``ignored_columns``
    are dropped on purpose and never count as drift.
    """
    mappings = contract.get("column_mappings") or {}
    ignored = set(contract.get("ignored_columns") or [])
    incoming = {}
    for col in batch_schema:
        name = mappings.get(col["name"], col["name"])
        if col["name"] in ignored or name in ignored:
            continue
        incoming[name] = col["type"]
    expected = {c["name"]: c for c in contract["columns"]}

    added = [{"name": n, "type": t} for n, t in incoming.items() if n not in expected]
    removed = [{"name": n, "type": c["type"]} for n, c in expected.items()
               if n not in incoming and not c.get("deprecated")]
    type_changed = []
    for n, t in incoming.items():
        if n in expected and expected[n]["type"] != t:
            old = expected[n]["type"]
            type_changed.append({"column": n, "from": old, "to": t, "widening": (old, t) in WIDENINGS})
    rename_candidates = [
        {"from": r["name"], "to": a["name"], "type": a["type"]}
        for r in removed for a in added if r["type"] == a["type"]
    ]
    return {
        "has_drift": bool(added or removed or type_changed),
        "added": added,
        "removed": removed,
        "type_changed": type_changed,
        "rename_candidates": rename_candidates,
    }
