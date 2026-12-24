"""Local stand-ins for the platforms in a typical modern data stack.

* ``postgres``  - operational app database (a private Postgres cluster)
* ``snowflake`` - Snowflake via fakesnow (source CRM data + the gold serving layer)
* ``lakehouse`` - Databricks-style Delta Lake (raw event source + bronze/silver/quarantine)
* ``landing``   - CSV drops from suppliers
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..control import ControlPlane
from .lakehouse import Lakehouse
from .landing import LandingZone
from .postgres import PostgresCluster, PostgresDB
from .snowflake import SnowflakeLocal


@dataclass
class Platforms:
    settings: Settings
    control: ControlPlane
    pg_cluster: PostgresCluster
    pg: PostgresDB
    snowflake: SnowflakeLocal
    lake: Lakehouse
    landing: LandingZone

    @classmethod
    def open(cls, settings: Settings) -> "Platforms":
        settings.ensure_dirs()
        cluster = PostgresCluster(settings.pg_data_dir, settings.pg_port, settings.pg_log, dsn=settings.pg_dsn)
        return cls(
            settings=settings,
            control=ControlPlane(settings.control_db),
            pg_cluster=cluster,
            pg=PostgresDB(cluster),
            snowflake=SnowflakeLocal(settings.snowflake_dir),
            lake=Lakehouse(settings.lakehouse_dir),
            landing=LandingZone(settings.landing_dir),
        )
