from __future__ import annotations

import pyarrow as pa
import pytest

from blindfold.checks import run_checks
from blindfold.transforms import RuleError, apply_rules, next_rule_id, validate_rule_shape


def load(con, rows, name="src"):
    con.register(name, pa.Table.from_pylist(rows))
    return name


def rows_of(con, view):
    return con.sql(f"SELECT * FROM {view}").fetch_arrow_table().to_pylist()


def test_text_rules_standardise_values(con):
    src = load(con, [{"id": 1, "status": " PAID "}, {"id": 2, "status": "Shipped"}, {"id": 3, "status": "done"}])
    res = apply_rules(con, src, [
        {"id": "trim_status", "type": "trim", "column": "status"},
        {"id": "lower_status", "type": "lowercase", "column": "status"},
        {"id": "map_status", "type": "map_values", "column": "status", "mapping": {"done": "shipped"}},
    ])
    assert [r["status"] for r in rows_of(con, res.clean_view)] == ["paid", "shipped", "shipped"]
    assert res.rows_in == res.rows_out == 3 and res.rows_quarantined == 0


def test_cast_quarantines_bad_values_with_the_rule_as_reason(con):
    src = load(con, [{"id": 1, "amount": "12.50"}, {"id": 2, "amount": "oops"}, {"id": 3, "amount": None}])
    res = apply_rules(con, src, [{"id": "cast_amount", "type": "cast", "column": "amount", "to": "double",
                                  "on_error": "quarantine"}])
    clean = rows_of(con, res.clean_view)
    assert [r["id"] for r in clean] == [1, 3]  # NULL stays NULL; only unparseable text is diverted
    assert clean[0]["amount"] == 12.5
    quarantined = rows_of(con, res.quarantine_view)
    assert [(r["id"], r["_quarantine_reason"]) for r in quarantined] == [("2", "cast_amount")]
    assert res.quarantine_rate == pytest.approx(1 / 3)


def test_cast_on_error_null_keeps_the_row(con):
    src = load(con, [{"id": 1, "amount": "oops"}])
    res = apply_rules(con, src, [{"id": "c", "type": "cast", "column": "amount", "to": "double", "on_error": "null"}])
    assert rows_of(con, res.clean_view) == [{"id": 1, "amount": None}]
    assert res.rows_quarantined == 0


def test_parse_timestamp_tries_formats_in_order(con):
    src = load(con, [{"id": 1, "ts": "2026-12-01 06:00:00"}, {"id": 2, "ts": "01/12/2026 06:00"}])
    only_iso = [{"id": "p", "type": "parse_timestamp", "column": "ts", "formats": ["%Y-%m-%d %H:%M:%S"],
                 "on_error": "quarantine"}]
    assert apply_rules(con, src, only_iso, prefix="a").rows_quarantined == 1
    both = [dict(only_iso[0], formats=["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"])]
    res = apply_rules(con, src, both, prefix="b")
    assert res.rows_quarantined == 0
    assert {str(r["ts"]) for r in rows_of(con, res.clean_view)} == {"2026-12-01 06:00:00"}


def test_mask_pii_redacts_embedded_contact_details(con):
    src = load(con, [{"id": 1, "notes": "call +1 415 555 0100 or mail jo@example.com"}, {"id": 2, "notes": "ok"}])
    res = apply_rules(con, src, [{"id": "m", "type": "mask_pii", "column": "notes", "method": "redact"}])
    notes = [r["notes"] for r in rows_of(con, res.clean_view)]
    assert "jo@example.com" not in notes[0] and "555" not in notes[0]
    assert "<email>" in notes[0] and "<phone>" in notes[0] and notes[1] == "ok"


def test_dedupe_keeps_the_newest_row(con):
    src = load(con, [{"id": 1, "v": "old", "at": 1}, {"id": 1, "v": "new", "at": 2}, {"id": 2, "v": "x", "at": 1}])
    res = apply_rules(con, src, [{"id": "d", "type": "dedupe", "keys": ["id"], "order_by": "at"}])
    assert sorted((r["id"], r["v"]) for r in rows_of(con, res.clean_view)) == [(1, "new"), (2, "x")]
    assert res.duplicates_removed == 1


def test_quarantine_if_and_scale(con):
    src = load(con, [{"id": 1, "amount": 1250.0}, {"id": 2, "amount": -5.0}])
    res = apply_rules(con, src, [
        {"id": "neg", "type": "quarantine_if", "when": {"column": "amount", "op": "lt", "value": 0},
         "label": "negative amount"},
        {"id": "cents", "type": "scale", "column": "amount", "factor": 0.01},
    ])
    assert rows_of(con, res.clean_view) == [{"id": 1, "amount": 12.5}]
    assert [r["_quarantine_reason"] for r in rows_of(con, res.quarantine_view)] == ["negative amount"]


def test_rule_shape_validation():
    with pytest.raises(RuleError):
        validate_rule_shape({"id": "x", "type": "drop_table"})
    with pytest.raises(RuleError):
        validate_rule_shape({"id": "x", "type": "map_values", "column": "c", "mapping": {}})
    assert next_rule_id([{"id": "trim_sku"}], {"type": "trim", "column": "sku"}) != "trim_sku"


def test_checks_report_counts_not_rows(con):
    src = load(con, [{"id": 1, "status": "paid", "amount": 10.0}, {"id": 1, "status": "lost", "amount": -1.0}])
    results = run_checks(con, src, [
        {"id": "status_values", "type": "accepted_values", "column": "status", "values": ["paid"]},
        {"id": "id_unique", "type": "unique", "columns": ["id"]},
        {"id": "amount_range", "type": "range", "column": "amount", "min": 0},
    ], pii=set())
    by_id = {r["id"]: r for r in results}
    assert not any(r["passed"] for r in results)
    assert by_id["status_values"]["failing"] == 1 and by_id["amount_range"]["failing"] == 1
