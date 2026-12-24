"""What an agent may learn about data: profiles describe shape, the guard scrubs anything that slips through."""

from __future__ import annotations

import json

import pyarrow as pa

from blindfold.guard import guard
from blindfold.profiling import profile_view

EMAILS = [f"user{i}@example.com" for i in range(30)]


def load(con, rows):
    con.register("v", pa.Table.from_pylist(rows))
    return "v"


def test_pii_columns_show_patterns_never_values(con):
    view = load(con, [{"email": e, "status": "paid" if i % 2 else "shipped"} for i, e in enumerate(EMAILS)])
    prof = profile_view(con, view, pii={"email"})
    text = json.dumps(prof, default=str)
    assert "example.com" not in text
    email = prof["columns"]["email"]
    assert email["pii"] and email["patterns"]["email"] == 1.0 and "domain" not in email
    assert prof["columns"]["status"]["domain"] == {"shipped": 15, "paid": 15}


def test_untagged_free_text_with_contact_details_is_flagged_not_shown(con):
    view = load(con, [{"notes": f"ring {e}"} for e in EMAILS[:5]] + [{"notes": "ok"}] * 5)
    col = profile_view(con, view, pii=set())["columns"]["notes"]
    assert col["pii_suspected"] and "domain" not in col
    assert "example.com" not in json.dumps(col)


def test_date_like_text_gets_evidence_not_a_value_list(con):
    view = load(con, [{"listed_at": "01/12/2026 06:00"}] * 12)
    col = profile_view(con, view, pii=set())["columns"]["listed_at"]
    assert "domain" not in col and col["domain_withheld"]
    ev = col["slash_date_evidence"]
    assert ev["first_part_gt_12"] == 0 and ev["second_part_gt_12"] == 0  # ambiguous on the 1st of December...
    assert ev["read_day_first"]["max"].startswith("2026-12-01")      # ...but only one reading is near "now"
    assert ev["read_month_first"]["max"].startswith("2026-01-12")


def test_numbers_get_ranges(con):
    view = load(con, [{"amount": float(a)} for a in (-5, 10, 20, 30)])
    col = profile_view(con, view, pii=set())["columns"]["amount"]
    assert (col["min"], col["max"], col["negatives"]) == (-5.0, 30.0, 1)


def test_guard_redacts_and_caps():
    safe, n = guard({"note": "mail jo@example.com or +44 20 7946 0958", "jo@example.com": 1,
                     "ts": "2026-12-01T06:00:00", "items": list(range(500))})
    text = json.dumps(safe)
    assert n == 3 and "example.com" not in text and "7946" not in text
    assert safe["ts"] == "2026-12-01T06:00:00"  # timestamps are not phone numbers
    assert len(safe["items"]) == 61 and "truncated" in safe["items"][-1]
    big, _ = guard({"blob": "x" * 50_000})
    assert big["truncated"] and len(big["preview"]) < 20_000


def test_phone_pattern_catches_international_numbers_and_spares_metadata(con):
    import re

    from blindfold.transforms import PHONE_IN_TEXT

    phones = ["+44 20 7946 0958", "+1 415 555 0100", "(415) 555-0100", "020 7946 0958", "+33 1 42 68 53 00",
              "+1-555-123-4567"]
    metadata = ["2026-12-01 06:00:00", "2026-12-01T06:00:00+00:00", "536825.78", "published (+87 / ~23)",
                "orders-20261209T200413-7b82", "01/12/2026 06:00", "mean 39504.22 vs baseline 392.90"]
    for s in phones + metadata:
        expected = s in phones
        assert bool(re.search(PHONE_IN_TEXT, s)) is expected, s
        assert con.execute("SELECT regexp_matches(?, ?)", [s, PHONE_IN_TEXT]).fetchall()[0][0] is expected, s
