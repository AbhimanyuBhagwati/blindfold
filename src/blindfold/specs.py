"""Change sets for the versioned specs.

Agents never hand in a whole new contract or transform spec. They hand in a
*change set* (upsert / remove rules, upsert / remove checks, schema changes),
and the same pure functions turn it into the proposed body for the dry run,
the apply operation and the policy engine. That way "what was tested", "what
was approved" and "what was applied" are provably the same thing: each
proposed body has a content hash.
"""

from __future__ import annotations

import copy
import hashlib
import re
from typing import Any

import duckdb

from .checks import validate_check
from .transforms import RuleError, apply_rules, next_rule_id, validate_rule_shape
from .util import DUCKDB_TYPE, LOGICAL_TYPES, WIDENINGS, dumps, qident

COLUMN_TAGS = ("pii", "free_text")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class SpecError(ValueError):
    """A change set that cannot be applied; the message is shown to the agent verbatim."""


def body_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(dumps({k: v for k, v in body.items() if k != "version"}).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# transform rules
# ---------------------------------------------------------------------------

def apply_rule_changes(spec: dict[str, Any], changes: dict[str, Any] | None) -> dict[str, Any]:
    """{"upsert": [rule, ...], "remove": [rule_id, ...]} -> new transform body.

    An upserted rule with an existing id replaces it in place; a new one is appended,
    or inserted before the rule named by its optional "before" key.
    """
    if not changes:
        return copy.deepcopy(spec)
    rules = copy.deepcopy(spec["rules"])
    ids = [r["id"] for r in rules]
    remove = list(changes.get("remove") or [])
    unknown = [r for r in remove if r not in ids]
    if unknown:
        raise SpecError(f"cannot remove unknown rule(s) {unknown}; rules are {ids}")
    rules = [r for r in rules if r["id"] not in remove]
    for raw in changes.get("upsert") or []:
        if not isinstance(raw, dict):
            raise SpecError("each upsert item must be a rule object")
        rule = copy.deepcopy(raw)
        before = rule.pop("before", None)
        if not rule.get("id"):
            rule["id"] = next_rule_id(rules, rule)
        if not _IDENT.match(str(rule["id"])):
            raise SpecError(f"rule id {rule['id']!r} must be snake_case")
        try:
            validate_rule_shape(rule)
        except RuleError as exc:
            raise SpecError(f"rule {rule['id']}: {exc}") from None
        idx = next((i for i, r in enumerate(rules) if r["id"] == rule["id"]), None)
        if idx is not None and not before:
            rules[idx] = rule
            continue
        if idx is not None:
            rules.pop(idx)
        if before:
            pos = next((i for i, r in enumerate(rules) if r["id"] == before), None)
            if pos is None:
                raise SpecError(f"'before' names unknown rule {before!r}")
            rules.insert(pos, rule)
        else:
            rules.append(rule)
    return dict(copy.deepcopy(spec), rules=rules)


# ---------------------------------------------------------------------------
# contract: checks and schema
# ---------------------------------------------------------------------------

def apply_check_changes(contract: dict[str, Any], changes: dict[str, Any] | None) -> dict[str, Any]:
    """{"upsert": [check, ...], "remove": [check_id, ...]} -> new contract body."""
    if not changes:
        return copy.deepcopy(contract)
    checks = copy.deepcopy(contract["checks"])
    ids = [c["id"] for c in checks]
    remove = list(changes.get("remove") or [])
    unknown = [c for c in remove if c not in ids]
    if unknown:
        raise SpecError(f"cannot remove unknown check(s) {unknown}; checks are {ids}")
    checks = [c for c in checks if c["id"] not in remove]
    for raw in changes.get("upsert") or []:
        check = copy.deepcopy(raw)
        try:
            validate_check(check)
        except ValueError as exc:
            raise SpecError(f"check {check.get('id')!r}: {exc}") from None
        idx = next((i for i, c in enumerate(checks) if c["id"] == check["id"]), None)
        if idx is None:
            checks.append(check)
        else:
            checks[idx] = check
    return dict(copy.deepcopy(contract), checks=checks)


def apply_schema_changes(contract: dict[str, Any], changes: dict[str, Any] | None) -> dict[str, Any]:
    """Schema evolution of a contract.

    add_columns     [{name, type, tags?}]   new contract columns
    change_types    [{column, type}]        change a column's expected type
    map_columns     [{source, target}]      incoming column `source` feeds contract column `target` (renames)
    ignore_columns  [name]                  incoming columns to drop on purpose
    retire_columns  [name]                  contract columns the source stopped sending (kept, NULL from now on)
    """
    if not changes:
        return copy.deepcopy(contract)
    new = copy.deepcopy(contract)
    cols = new["columns"]
    by_name = {c["name"]: c for c in cols}

    for add in changes.get("add_columns") or []:
        name, typ = add.get("name"), add.get("type")
        if not _IDENT.match(str(name)):
            raise SpecError(f"column name {name!r} must be snake_case")
        if name in by_name:
            raise SpecError(f"column {name!r} already exists in the contract")
        if typ not in LOGICAL_TYPES:
            raise SpecError(f"type of {name!r} must be one of {LOGICAL_TYPES}")
        tags = list(add.get("tags") or [])
        bad = [t for t in tags if t not in COLUMN_TAGS]
        if bad:
            raise SpecError(f"unknown tag(s) {bad}; tags are {COLUMN_TAGS}")
        col = {"name": name, "type": typ}
        if tags:
            col["tags"] = tags
        cols.append(col)
        by_name[name] = col

    for ch in changes.get("change_types") or []:
        name, typ = ch.get("column"), ch.get("type")
        if name not in by_name:
            raise SpecError(f"unknown contract column {name!r}")
        if typ not in LOGICAL_TYPES:
            raise SpecError(f"type must be one of {LOGICAL_TYPES}")
        by_name[name]["type"] = typ

    mappings = dict(new.get("column_mappings") or {})
    for m in changes.get("map_columns") or []:
        src, target = m.get("source"), m.get("target")
        if not _IDENT.match(str(src)):
            raise SpecError(f"source column {src!r} must be a lower-case identifier")
        if target not in by_name:
            raise SpecError(f"map target {target!r} is not a contract column")
        if src in by_name and src != target:
            raise SpecError(f"{src!r} is itself a contract column; map a source name that is not")
        if target in (changes.get("retire_columns") or []) or by_name[target].get("deprecated"):
            raise SpecError(f"map target {target!r} is retired (NULL from now on); a renamed column keeps its "
                            "contract column, so map the new name onto it without retiring it")
        mappings[src] = target
    new["column_mappings"] = mappings

    ignored = list(new.get("ignored_columns") or [])
    for name in changes.get("ignore_columns") or []:
        if name in by_name and not by_name[name].get("deprecated"):
            raise SpecError(f"{name!r} is a contract column; use retire_columns to stop expecting it")
        if name not in ignored:
            ignored.append(name)
    new["ignored_columns"] = ignored

    for name in changes.get("retire_columns") or []:
        if name not in by_name:
            raise SpecError(f"unknown contract column {name!r}")
        by_name[name]["deprecated"] = True
    return new


# ---------------------------------------------------------------------------
# static validation of a (proposed) contract + transform pair
# ---------------------------------------------------------------------------

def output_columns(contract: dict[str, Any], spec: dict[str, Any]) -> dict[str, str]:
    """Compile the transform against an empty relation shaped like the contract; returns silver columns."""
    con = duckdb.connect()
    try:
        cols = ", ".join(f"CAST(NULL AS {DUCKDB_TYPE[c['type']]}) AS {qident(c['name'])}" for c in contract["columns"])
        con.execute(f"CREATE TEMP VIEW v_src AS SELECT {cols} WHERE FALSE")
        try:
            result = apply_rules(con, "v_src", spec["rules"], prefix="v")
        except RuleError as exc:
            raise SpecError(f"transform does not compile: {exc}") from None
        except duckdb.Error as exc:
            raise SpecError(f"transform does not compile: {str(exc).splitlines()[0]}") from None
        return {r[0]: r[1] for r in con.execute(f"DESCRIBE {result.clean_view}").fetchall()}
    finally:
        con.close()


def validate_pair(contract: dict[str, Any], spec: dict[str, Any]) -> dict[str, str]:
    names = [c["name"] for c in contract["columns"]]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SpecError(f"duplicate contract columns {dupes}")
    out = output_columns(contract, spec)
    for check in contract["checks"]:
        needed = check.get("columns") or [check.get("column")]
        missing = [c for c in needed if c not in out]
        if missing:
            raise SpecError(f"check {check['id']!r} refers to {missing}, which the silver output does not have "
                            f"(silver columns: {sorted(out)})")
    return out


# ---------------------------------------------------------------------------
# diffs (for the policy engine, the audit log and humans)
# ---------------------------------------------------------------------------

def _by_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {i["id"]: i for i in items}


def diff_items(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    o, n = _by_id(old), _by_id(new)
    return {
        "added": [n[k] for k in n if k not in o],
        "removed": [o[k] for k in o if k not in n],
        "changed": [{"id": k, "old": o[k], "new": n[k]} for k in n if k in o and o[k] != n[k]],
    }


def diff_columns(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    o = {c["name"]: c for c in old["columns"]}
    n = {c["name"]: c for c in new["columns"]}
    out: dict[str, Any] = {
        "added": [n[k] for k in n if k not in o],
        "type_changes": [{"column": k, "from": o[k]["type"], "to": n[k]["type"],
                          "widening": (o[k]["type"], n[k]["type"]) in WIDENINGS}
                         for k in n if k in o and o[k]["type"] != n[k]["type"]],
        "retired": [k for k in n if k in o and n[k].get("deprecated") and not o[k].get("deprecated")],
        "tags_removed": [{"column": k, "tags": sorted(set(o[k].get("tags") or []) - set(n[k].get("tags") or []))}
                         for k in n if k in o and set(o[k].get("tags") or []) - set(n[k].get("tags") or [])],
    }
    om, nm = old.get("column_mappings") or {}, new.get("column_mappings") or {}
    out["mappings_added"] = {k: v for k, v in nm.items() if om.get(k) != v}
    out["ignored_added"] = [c for c in new.get("ignored_columns") or [] if c not in (old.get("ignored_columns") or [])]
    return out


def is_empty_diff(d: dict[str, Any]) -> bool:
    return not any(v for v in d.values())
