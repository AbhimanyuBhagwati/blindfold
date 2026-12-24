from __future__ import annotations

import copy
import shutil
import socket

import duckdb
import pytest

from blindfold.contracts import DEFAULT_CONTRACTS, DEFAULT_TRANSFORMS

requires_postgres = pytest.mark.skipif(
    not (shutil.which("initdb") and shutil.which("pg_ctl")),
    reason="needs the local Postgres binaries (initdb, pg_ctl)",
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


@pytest.fixture
def contract():
    """Factory: version-1 contract body of an entity, as installed in the control plane."""
    def make(entity: str) -> dict:
        return dict(copy.deepcopy(DEFAULT_CONTRACTS[entity]), entity=entity, column_mappings={}, ignored_columns=[])
    return make


@pytest.fixture
def transform():
    """Factory: version-1 transform spec of an entity."""
    def make(entity: str) -> dict:
        return {"entity": entity, "rules": copy.deepcopy(DEFAULT_TRANSFORMS[entity])}
    return make
