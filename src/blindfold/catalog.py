"""The data estate: source entities across four platforms, their medallion layers, and gold marts.

Dataset ids used everywhere (and by the agents):
    source.<entity>      the system of record (Postgres / Snowflake / Delta / CSV files)
    bronze.<entity>      raw, append-only Delta table, one commit per batch
    silver.<entity>      cleaned, conformed, de-duplicated Delta table (upserted)
    quarantine.<entity>  rows that a transform rule refused, with the reason
    gold.<mart>          Snowflake marts in ANALYTICS.MARTS
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    name: str
    platform: str  # postgres | snowflake | databricks | files
    location: str
    primary_key: tuple[str, ...]
    cursor: str  # watermark column, or "__delta_version__" / "__files__"
    order_by: str  # newest-wins column used when upserting into silver
    owner: str
    description: str


ENTITIES: dict[str, Entity] = {
    e.name: e
    for e in [
        Entity("customers", "postgres", "shop.public.customers", ("customer_id",), "updated_at", "updated_at",
               "app-team", "Customer accounts from the shop app database."),
        Entity("orders", "postgres", "shop.public.orders", ("order_id",), "updated_at", "updated_at",
               "app-team", "Orders from the shop app database; rows are updated as status changes."),
        Entity("campaign_touches", "snowflake", "CRM.MARKETING.CAMPAIGN_TOUCHES", ("touch_id",), "loaded_at",
               "loaded_at", "marketing", "Marketing touches per customer email, loaded by the CRM team in Snowflake."),
        Entity("web_events", "databricks", "lakehouse.raw.web_events", ("event_id",), "__delta_version__",
               "event_ts", "web-platform", "Clickstream written by the web tier into a Delta table."),
        Entity("products", "files", "landing/products/*.csv", ("sku",), "__files__", "listed_at",
               "supplier-feed", "Product catalog CSV files dropped by suppliers."),
    ]
}


@dataclass(frozen=True)
class Mart:
    name: str  # Snowflake table name in ANALYTICS.MARTS
    depends_on: tuple[str, ...]
    description: str
    sql: str  # DuckDB SQL over views named silver_<entity>
    reconciliation: tuple[dict, ...] = field(default_factory=tuple)


MARTS: dict[str, Mart] = {
    m.name: m
    for m in [
        Mart(
            "DAILY_REVENUE",
            ("orders", "customers"),
            "Revenue per day and country from paid or shipped orders.",
            """
            SELECT CAST(o.order_ts AS DATE) AS order_date,
                   COALESCE(c.country, 'UNKNOWN') AS country,
                   COUNT(*) AS orders,
                   ROUND(SUM(o.total_amount), 2) AS revenue,
                   ROUND(AVG(o.total_amount), 2) AS avg_order_value
            FROM silver_orders o
            LEFT JOIN silver_customers c USING (customer_id)
            WHERE o.status IN ('paid', 'shipped')
            GROUP BY 1, 2
            ORDER BY 1, 2
            """,
            (
                {"name": "revenue_matches_silver",
                 "mart_sql": "SELECT ROUND(SUM(revenue), 2) FROM mart",
                 "silver_sql": "SELECT ROUND(SUM(total_amount), 2) FROM silver_orders WHERE status IN ('paid','shipped')",
                 "tolerance": 0.05},
            ),
        ),
        Mart(
            "CUSTOMER_360",
            ("customers", "orders", "campaign_touches", "web_events"),
            "One row per customer: orders, lifetime value, marketing touches and web sessions.",
            """
            WITH o AS (
                SELECT customer_id, COUNT(*) AS orders,
                       SUM(total_amount) FILTER (WHERE status IN ('paid', 'shipped')) AS lifetime_value,
                       MAX(order_ts) AS last_order_at
                FROM silver_orders GROUP BY 1
            ), t AS (
                SELECT customer_email_hash AS email_hash, COUNT(*) AS touches,
                       arg_max(channel, touched_at) AS last_channel
                FROM silver_campaign_touches GROUP BY 1
            ), w AS (
                SELECT customer_id, COUNT(DISTINCT session_id) AS sessions
                FROM silver_web_events WHERE customer_id IS NOT NULL GROUP BY 1
            )
            SELECT c.customer_id, c.country, c.created_at AS customer_since,
                   COALESCE(o.orders, 0) AS orders,
                   ROUND(COALESCE(o.lifetime_value, 0), 2) AS lifetime_value,
                   o.last_order_at,
                   COALESCE(t.touches, 0) AS campaign_touches,
                   t.last_channel AS last_campaign_channel,
                   COALESCE(w.sessions, 0) AS web_sessions
            FROM silver_customers c
            LEFT JOIN o USING (customer_id)
            LEFT JOIN t ON t.email_hash = c.email_hash
            LEFT JOIN w USING (customer_id)
            ORDER BY c.customer_id
            """,
            (
                {"name": "one_row_per_customer",
                 "mart_sql": "SELECT COUNT(*) FROM mart",
                 "silver_sql": "SELECT COUNT(*) FROM silver_customers",
                 "tolerance": 0},
            ),
        ),
        Mart(
            "PRODUCT_SALES",
            ("orders", "products"),
            "Units and revenue per product category.",
            """
            SELECT COALESCE(p.category, 'unknown') AS category,
                   COUNT(*) AS orders,
                   CAST(SUM(o.quantity) AS BIGINT) AS units,
                   ROUND(SUM(o.total_amount), 2) AS revenue
            FROM silver_orders o
            LEFT JOIN silver_products p USING (sku)
            WHERE o.status IN ('paid', 'shipped')
            GROUP BY 1
            ORDER BY revenue DESC
            """,
            (
                {"name": "units_match_silver",
                 "mart_sql": "SELECT SUM(units) FROM mart",
                 "silver_sql": "SELECT SUM(quantity) FROM silver_orders WHERE status IN ('paid','shipped')",
                 "tolerance": 0},
            ),
        ),
    ]
}

LAYERS = ("source", "bronze", "silver", "quarantine")


def entity(name: str) -> Entity:
    if name not in ENTITIES:
        raise KeyError(f"unknown entity {name!r}; known: {sorted(ENTITIES)}")
    return ENTITIES[name]


def parse_dataset(dataset: str) -> tuple[str, str]:
    """'silver.orders' -> ('silver', 'orders'); 'gold.daily_revenue' -> ('gold', 'DAILY_REVENUE')."""
    if "." not in dataset:
        raise ValueError(f"dataset ids look like <layer>.<name>, e.g. silver.orders (got {dataset!r})")
    layer, name = dataset.split(".", 1)
    if layer == "gold":
        mart = name.upper()
        if mart not in MARTS:
            raise KeyError(f"unknown mart {name!r}; known: {sorted(m.lower() for m in MARTS)}")
        return layer, mart
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer!r}; use one of {LAYERS + ('gold',)}")
    entity(name)
    return layer, name


def all_datasets() -> list[str]:
    out = [f"{layer}.{e}" for e in ENTITIES for layer in LAYERS]
    out += [f"gold.{m.lower()}" for m in MARTS]
    return out


def lineage() -> list[tuple[str, str]]:
    edges = []
    for e in ENTITIES:
        edges += [(f"source.{e}", f"bronze.{e}"), (f"bronze.{e}", f"silver.{e}"), (f"bronze.{e}", f"quarantine.{e}")]
    for m in MARTS.values():
        edges += [(f"silver.{d}", f"gold.{m.name.lower()}") for d in m.depends_on]
    return edges


def marts_depending_on(entities: set[str]) -> list[str]:
    return [m.name for m in MARTS.values() if entities & set(m.depends_on)]
