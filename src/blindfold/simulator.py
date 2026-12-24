"""A small, deterministic world that keeps producing data into all four sources.

``seed()`` creates the sources and an initial load; every ``tick()`` advances
a simulated clock by one hour and writes a realistic increment. Chaos
scenarios inject the failures real pipelines meet, some one-off and some
persistent (upstream changed for good, so the *pipeline definition* must change).

All names, emails (example.com) and phone numbers (555) are synthetic.
"""

from __future__ import annotations

import csv
import datetime as dt
import random
import uuid
from typing import Any

import pyarrow as pa

from .platforms import Platforms

SIM_START = dt.datetime(2026, 12, 1, 0, 0, 0)

CHAOS: dict[str, str] = {
    "new_column": "Postgres customers gains a loyalty_tier column (persistent).",
    "type_change": "Postgres orders.quantity becomes NUMERIC(10,2) (persistent).",
    "rename_column": "Snowflake CRM renames CHANNEL to MEDIUM (persistent).",
    "enum_drift": "Order status values arrive in mixed case, plus a new 'refunded' status (persistent).",
    "unit_change": "The shop app starts writing total_amount in cents (persistent).",
    "pii_leak": "Order notes start carrying customer emails and phone numbers (persistent).",
    "date_format": "Supplier CSVs switch listed_at to DD/MM/YYYY HH:MM (persistent).",
    "duplicates": "The web tier replays ~15% of this hour's events (one-off).",
    "volume_drop": "Only ~5% of the usual web events arrive this hour (one-off).",
    "null_spike": "Half of this hour's new customers have no email (one-off).",
    "negative_values": "~8% of this hour's orders carry negative amounts (one-off).",
    "stale_source": "The CRM load stops for the next 4 hours (freshness breach).",
    "warehouse_edit": "Someone hand-edits ANALYTICS.MARTS.DAILY_REVENUE in Snowflake: US revenue +15% (one-off).",
}

FIRST = ["Avery", "Jordan", "Riley", "Casey", "Morgan", "Quinn", "Rowan", "Sage", "Taylor", "Emerson", "Harper",
         "Kai", "Logan", "Parker", "Reese", "Skyler", "Dakota", "Finley", "Hayden", "Jamie"]
LAST = ["Stone", "Rivers", "Hale", "Brooks", "Ellis", "Frost", "Lane", "Marsh", "North", "Pike", "Reed", "Shaw",
        "Vale", "West", "Wren", "Ash", "Bell", "Cole", "Dale", "Gray"]
COUNTRIES = ["US"] * 8 + ["CA", "GB", "DE", "FR", "IN", "AU", "BR", "JP", "MX"]
CATEGORIES = {"tents": (120, 600), "backpacks": (40, 260), "footwear": (60, 240), "apparel": (20, 180),
              "climbing": (15, 320), "camp_kitchen": (10, 140), "lighting": (8, 90), "navigation": (25, 400)}
SUPPLIERS = ["Northwind Gear Co", "Summit Supply", "Trailhead Wholesale", "Basecamp Traders"]
CAMPAIGNS = ["winter_launch", "holiday_sale", "loyalty_reengage", "new_arrivals", "free_shipping"]
CHANNELS = ["email", "paid_search", "social", "display", "affiliate"]
EVENT_TYPES = ["page_view"] * 6 + ["search"] * 2 + ["add_to_cart", "checkout", "purchase"]
DEVICES = ["desktop"] * 4 + ["mobile"] * 5 + ["tablet"]
NOTES = [None] * 7 + ["gift wrap please", "leave at the front door", "deliver after 5pm", "fragile"]
TIERS = ["bronze", "silver", "gold", "platinum"]


class Simulator:
    def __init__(self, platforms: Platforms):
        self.p = platforms
        self.c = platforms.control

    # ------------------------------------------------------------------ clock & rng
    def now(self) -> dt.datetime:
        value = self.c.get_state("sim.now")
        return dt.datetime.fromisoformat(value) if value else SIM_START

    def _rng(self) -> random.Random:
        tick = int(self.c.get_state("sim.tick", 0))
        return random.Random(1000 + tick)

    def _flag(self, name: str, default: Any = None) -> Any:
        return self.c.get_state(f"sim.flag.{name}", default)

    def _set_flag(self, name: str, value: Any) -> None:
        self.c.set_state(f"sim.flag.{name}", value)

    @staticmethod
    def _utc(ts: dt.datetime) -> dt.datetime:
        return ts.replace(tzinfo=dt.timezone.utc)

    # ------------------------------------------------------------------ setup
    def setup_sources(self) -> None:
        pg = self.p.pg
        pg.execute("""
            CREATE TABLE IF NOT EXISTS customers (
              customer_id BIGINT PRIMARY KEY, email TEXT, full_name TEXT, phone TEXT, country TEXT,
              created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL)""")
        pg.execute("""
            CREATE TABLE IF NOT EXISTS orders (
              order_id BIGINT PRIMARY KEY, customer_id BIGINT, sku TEXT, quantity INT,
              total_amount NUMERIC(12,2), currency TEXT, status TEXT, notes TEXT,
              order_ts TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL)""")
        self.p.snowflake.execute_many("CRM", [
            "CREATE SCHEMA IF NOT EXISTS CRM.MARKETING",
            "CREATE TABLE IF NOT EXISTS CRM.MARKETING.CAMPAIGN_TOUCHES (TOUCH_ID NUMBER(38,0), CUSTOMER_EMAIL "
            "VARCHAR, CAMPAIGN VARCHAR, CHANNEL VARCHAR, TOUCHED_AT TIMESTAMP_NTZ, COST NUMBER(10,2), "
            "LOADED_AT TIMESTAMP_NTZ)",
        ])
        self.p.snowflake.execute_many("ANALYTICS", ["CREATE SCHEMA IF NOT EXISTS ANALYTICS.MARTS"])
        self.p.landing.folder("products")

    def seed(self) -> dict[str, int]:
        if self.c.get_state("sim.seeded"):
            return {}
        self.setup_sources()
        rng = random.Random(7)
        t0 = SIM_START - dt.timedelta(days=30)
        products = self._new_products(rng, 80, start=1)
        self.c.set_state("sim.products", products)
        self._write_products_csv(products, SIM_START - dt.timedelta(hours=1), "seed")
        customers = self._insert_customers(rng, 300, t0, SIM_START, start_id=1)
        orders = self._insert_orders(rng, 1200, t0, SIM_START, start_id=1, customer_max=300)
        # the shop was busy in the hour before the simulation starts (keeps freshness honest from tick 0)
        self._update_customers(rng, 6, SIM_START - dt.timedelta(hours=1), SIM_START)
        self._update_orders(rng, 25, SIM_START - dt.timedelta(hours=1), SIM_START)
        touches = self._insert_touches(rng, 900, t0, SIM_START, start_id=1)
        events = self._append_events(rng, 3000, t0, SIM_START)
        self.c.set_state("sim.now", SIM_START.isoformat())
        self.c.set_state("sim.tick", 0)
        self.c.set_state("sim.seeded", True)
        return {"customers": customers, "orders": orders, "campaign_touches": touches, "web_events": events,
                "products": len(products)}

    # ------------------------------------------------------------------ tick
    def tick(self, chaos: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        unknown = [c for c in chaos if c not in CHAOS]
        if unknown:
            raise ValueError(f"unknown chaos {unknown}; choose from {sorted(CHAOS)}")
        tick = int(self.c.get_state("sim.tick", 0)) + 1
        self.c.set_state("sim.tick", tick)
        rng = self._rng()
        start = self.now()
        end = start + dt.timedelta(hours=1)
        summary: dict[str, Any] = {"tick": tick, "window": [start.isoformat(), end.isoformat()], "chaos": list(chaos)}

        # persistent switches
        for name in ("new_column", "type_change", "rename_column", "enum_drift", "unit_change", "pii_leak",
                     "date_format"):
            if name in chaos and not self._flag(name):
                self._apply_persistent(name)
        if "stale_source" in chaos:
            self._set_flag("stale_ticks", 4)

        max_customer = int(self.p.pg.scalar("SELECT COALESCE(MAX(customer_id), 0) FROM customers"))
        n_new = rng.randint(15, 25)
        summary["customers"] = self._insert_customers(rng, n_new, start, end, start_id=max_customer + 1,
                                                      null_email_rate=0.5 if "null_spike" in chaos else 0.0)
        self._update_customers(rng, 6, start, end)

        max_order = int(self.p.pg.scalar("SELECT COALESCE(MAX(order_id), 0) FROM orders"))
        summary["orders"] = self._insert_orders(rng, rng.randint(60, 90), start, end, start_id=max_order + 1,
                                                customer_max=max_customer + n_new,
                                                negative_rate=0.08 if "negative_values" in chaos else 0.0)
        summary["order_updates"] = self._update_orders(rng, 25, start, end)

        stale = int(self._flag("stale_ticks", 0) or 0)
        if stale > 0:
            self._set_flag("stale_ticks", stale - 1)
            summary["campaign_touches"] = 0
        else:
            max_touch = int(self.p.snowflake.scalar("CRM", "SELECT COALESCE(MAX(TOUCH_ID), 0) FROM "
                                                           "CRM.MARKETING.CAMPAIGN_TOUCHES"))
            summary["campaign_touches"] = self._insert_touches(rng, rng.randint(50, 80), start, end, max_touch + 1)

        n_events = rng.randint(220, 300)
        if "volume_drop" in chaos:
            n_events = max(5, n_events // 20)
        summary["web_events"] = self._append_events(rng, n_events, start, end,
                                                    duplicate_rate=0.15 if "duplicates" in chaos else 0.0)

        summary["products"] = self._product_update(rng, end)
        if "warehouse_edit" in chaos and self.p.snowflake.table_exists("ANALYTICS", "MARTS", "DAILY_REVENUE"):
            self.p.snowflake.execute("ANALYTICS", "UPDATE ANALYTICS.MARTS.DAILY_REVENUE "
                                                  "SET REVENUE = ROUND(REVENUE * 1.15, 2) WHERE COUNTRY = 'US'")
            summary["warehouse_edit"] = "ANALYTICS.MARTS.DAILY_REVENUE (US rows)"
        self.c.set_state("sim.now", end.isoformat())
        return summary

    def _apply_persistent(self, name: str) -> None:
        if name == "new_column":
            self.p.pg.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS loyalty_tier TEXT")
        elif name == "type_change":
            self.p.pg.execute("ALTER TABLE orders ALTER COLUMN quantity TYPE NUMERIC(10,2)")
        elif name == "rename_column":
            self.p.snowflake.execute("CRM", "ALTER TABLE CRM.MARKETING.CAMPAIGN_TOUCHES RENAME COLUMN CHANNEL TO MEDIUM")
        elif name == "unit_change":
            # The app now stores cents everywhere; rows already loaded keep their (dollar) values downstream.
            self.p.pg.execute("UPDATE orders SET total_amount = total_amount * 100")
        self._set_flag(name, True)

    # ------------------------------------------------------------------ generators
    @staticmethod
    def _ts(rng: random.Random, start: dt.datetime, end: dt.datetime) -> dt.datetime:
        span = max(1, int((end - start).total_seconds()) - 1)
        return (start + dt.timedelta(seconds=rng.randint(0, span))).replace(microsecond=0)

    def _insert_customers(self, rng, n, start, end, start_id, null_email_rate=0.0) -> int:
        loyalty = bool(self._flag("new_column"))
        rows = []
        for i in range(n):
            cid = start_id + i
            first, last = rng.choice(FIRST), rng.choice(LAST)
            email = None if rng.random() < null_email_rate else f"{first}.{last}{cid}@example.com".lower()
            if email and rng.random() < 0.03:
                email = f"  {email.upper()} "  # messy but fixable by trim/lowercase rules
            phone = f"+1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
            ts = self._ts(rng, start, end)
            row = [cid, email, f"{first} {last}", phone, rng.choice(COUNTRIES), self._utc(ts), self._utc(ts)]
            if loyalty:
                row.append(rng.choice(TIERS))
            rows.append(row)
        cols = "customer_id, email, full_name, phone, country, created_at, updated_at" + (", loyalty_tier" if loyalty else "")
        self.p.pg.executemany(f"INSERT INTO customers ({cols}) VALUES ({', '.join(['%s'] * len(rows[0]))})", rows)
        return n

    def _update_customers(self, rng, n, start, end) -> None:
        ids = [r[0] for r in self.p.pg.query("SELECT customer_id FROM customers ORDER BY random() LIMIT %s", (n,))]
        for cid in ids:
            self.p.pg.execute("UPDATE customers SET country = %s, updated_at = %s WHERE customer_id = %s",
                              (rng.choice(COUNTRIES), self._utc(self._ts(rng, start, end)), cid))

    def _order_status(self, rng, base: str) -> str:
        if self._flag("enum_drift") and rng.random() < 0.35:
            return {"pending": "Pending", "paid": "PAID", "shipped": "Shipped", "cancelled": "CANCELLED"}[base]
        return base

    def _insert_orders(self, rng, n, start, end, start_id, customer_max, negative_rate=0.0) -> int:
        products = self.c.get_state("sim.products", [])
        cents = bool(self._flag("unit_change"))
        leak = bool(self._flag("pii_leak"))
        rows = []
        for i in range(n):
            oid = start_id + i
            product = rng.choice(products)
            qty = rng.randint(1, 4)
            amount = round(product["price"] * qty * rng.uniform(0.9, 1.0), 2)
            if rng.random() < negative_rate:
                amount = -amount
            if cents:
                amount = round(amount * 100, 2)
            note = rng.choice(NOTES)
            if leak and rng.random() < 0.3:
                note = rng.choice([f"call me at +1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
                                   f"email receipt to buyer{oid}@example.com"])
            ts = self._ts(rng, start, end)
            status = self._order_status(rng, rng.choice(["pending", "paid", "paid"]))
            rows.append([oid, rng.randint(1, customer_max), product["sku"], qty, amount, "USD", status, note,
                         self._utc(ts), self._utc(ts)])
        self.p.pg.executemany(
            "INSERT INTO orders (order_id, customer_id, sku, quantity, total_amount, currency, status, notes, "
            "order_ts, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", rows)
        return n

    def _update_orders(self, rng, n, start, end) -> int:
        rows = self.p.pg.query("SELECT order_id, lower(status) FROM orders WHERE lower(status) IN ('pending', 'paid') "
                               "ORDER BY random() LIMIT %s", (n,))
        for oid, status in rows:
            if status == "pending":
                new = "paid" if rng.random() < 0.8 else "cancelled"
            else:
                new = "shipped"
            if self._flag("enum_drift") and new == "shipped" and rng.random() < 0.1:
                new_status = "refunded"
            else:
                new_status = self._order_status(rng, new)
            self.p.pg.execute("UPDATE orders SET status = %s, updated_at = %s WHERE order_id = %s",
                              (new_status, self._utc(self._ts(rng, start, end)), oid))
        return len(rows)

    def _insert_touches(self, rng, n, start, end, start_id) -> int:
        emails = [r[0] for r in self.p.pg.query("SELECT email FROM customers WHERE email IS NOT NULL")]
        channel_col = "MEDIUM" if self._flag("rename_column") else "CHANNEL"
        rows = []
        loaded = end.replace(microsecond=0)
        for i in range(n):
            ts = self._ts(rng, start, end)
            rows.append({"TOUCH_ID": start_id + i, "CUSTOMER_EMAIL": rng.choice(emails),
                         "CAMPAIGN": rng.choice(CAMPAIGNS), channel_col: rng.choice(CHANNELS), "TOUCHED_AT": ts,
                         "COST": round(rng.uniform(0.05, 4.0), 2), "LOADED_AT": loaded})
        table = pa.Table.from_pylist(rows)
        self.p.snowflake.append_rows("CRM", "MARKETING", "CAMPAIGN_TOUCHES", table)
        return n

    def _append_events(self, rng, n, start, end, duplicate_rate=0.0) -> int:
        rows = []
        for _ in range(n):
            logged_in = rng.random() < 0.6
            sku = f"SKU-{rng.randint(1, 80):04d}"
            etype = rng.choice(EVENT_TYPES)
            rows.append({
                "event_id": str(uuid.UUID(int=rng.getrandbits(128))),
                "session_id": f"s-{rng.getrandbits(40):010x}",
                "customer_id": rng.randint(1, 300) if logged_in else None,
                "event_type": etype,
                "url": "/search" if etype == "search" else f"/products/{sku.lower()}",
                "device": rng.choice(DEVICES),
                "event_ts": self._ts(rng, start, end),
            })
        if duplicate_rate:
            rows += [dict(r) for r in rng.sample(rows, int(len(rows) * duplicate_rate))]
        schema = pa.schema([("event_id", pa.string()), ("session_id", pa.string()), ("customer_id", pa.int64()),
                            ("event_type", pa.string()), ("url", pa.string()), ("device", pa.string()),
                            ("event_ts", pa.timestamp("us"))])
        self.p.lake.append("raw.web_events", pa.Table.from_pylist(rows, schema=schema), actor="web-tier",
                           configuration={"delta.enableChangeDataFeed": "true"})
        return len(rows)

    def _new_products(self, rng, n, start) -> list[dict[str, Any]]:
        out = []
        for i in range(n):
            cat = rng.choice(list(CATEGORIES))
            lo, hi = CATEGORIES[cat]
            out.append({"sku": f"SKU-{start + i:04d}", "name": f"{cat.replace('_', ' ').title()} Model {start + i}",
                        "category": cat, "price": round(rng.uniform(lo, hi), 2), "currency": "USD",
                        "supplier": rng.choice(SUPPLIERS)})
        return out

    def _product_update(self, rng, at: dt.datetime) -> int:
        catalog = self.c.get_state("sim.products", [])
        changed = []
        for p in rng.sample(catalog, min(len(catalog), rng.randint(6, 10))):
            p["price"] = round(p["price"] * rng.uniform(0.9, 1.1), 2)  # price update, same product
            changed.append(dict(p))
        new = self._new_products(rng, rng.randint(1, 3), start=len(catalog) + 1)
        catalog += new
        self.c.set_state("sim.products", catalog)
        self._write_products_csv(changed + new, at, at.strftime("%Y%m%dT%H%M"))
        return len(changed) + len(new)

    def _write_products_csv(self, products: list[dict[str, Any]], at: dt.datetime, tag: str) -> None:
        day_first = bool(self._flag("date_format"))
        path = self.p.landing.folder("products") / f"products_{tag}.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sku", "name", "category", "price", "currency", "supplier", "listed_at"])
            for p in products:
                listed = at.strftime("%d/%m/%Y %H:%M") if day_first else at.strftime("%Y-%m-%d %H:%M:%S")
                w.writerow([p["sku"], p["name"], p["category"], f"{p['price']:.2f}", p["currency"], p["supplier"], listed])
