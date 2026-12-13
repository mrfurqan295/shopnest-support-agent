"""Postgres access: one connection pool and a few query helpers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from support_agent.config import get_settings

SCHEMA_PATH = Path(__file__).parent / "sql" / "schema.sql"

Params = Sequence[Any] | Mapping[str, Any] | None
Connection = psycopg.Connection[DictRow]


@cache
def get_pool() -> ConnectionPool[Connection]:
    """One small pool per process. Needs the schema, because it registers `vector`."""
    return ConnectionPool(
        get_settings().database_url.get_secret_value(),
        min_size=1,
        max_size=5,
        timeout=10,
        kwargs={"row_factory": dict_row},
        configure=register_vector,
        # A hosted database drops idle connections. One small round trip finds that out.
        check=ConnectionPool.check_connection,
        open=True,
    )


def close_pool() -> None:
    if get_pool.cache_info().currsize:
        get_pool().close()
    get_pool.cache_clear()


def apply_schema() -> None:
    """Create missing tables and indexes. Safe to run again."""
    with psycopg.connect(get_settings().database_url.get_secret_value()) as conn:
        conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


@contextmanager
def transaction() -> Iterator[Connection]:
    """A connection that commits at the end, or rolls back on any error."""
    with get_pool().connection() as conn:
        yield conn


def fetch_all(sql: str, params: Params = None) -> list[dict[str, Any]]:
    with transaction() as conn:
        return conn.execute(sql, params).fetchall()


def fetch_one(sql: str, params: Params = None) -> dict[str, Any] | None:
    with transaction() as conn:
        return conn.execute(sql, params).fetchone()


def store_today() -> date:
    """The shop's current date: the day its data was seeded, not the real date."""
    row = fetch_one("SELECT value FROM store_meta WHERE key = 'store_today'")
    if row is None:
        raise RuntimeError("No shop data yet. Run: python -m data.seed.generate_data")
    return date.fromisoformat(row["value"])
