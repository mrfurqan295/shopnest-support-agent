"""The schema, the query helpers and the shop data in a real Postgres."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import psycopg
import pytest

from data.seed.generate_data import Dataset, load
from support_agent import db
from tests.conftest import TEST_DATABASE_URL


def _count(table: str) -> int:
    row = db.fetch_one(f"SELECT count(*) AS n FROM {table}")
    assert row is not None
    return row["n"]


def test_the_schema_can_be_applied_again(shop: Dataset) -> None:
    db.apply_schema()
    assert _count("orders") == len(shop.orders)


def test_every_row_is_loaded(shop: Dataset) -> None:
    for table in (
        "customers",
        "products",
        "orders",
        "order_items",
        "shipments",
        "tracking_events",
        "refunds",
    ):
        assert _count(table) == len(getattr(shop, table)), table


def test_loading_again_replaces_the_data(shop: Dataset) -> None:
    load(shop)
    assert _count("orders") == len(shop.orders)


def test_loading_clears_tickets_and_pending_actions(shop: Dataset) -> None:
    with db.transaction() as conn:
        conn.execute("INSERT INTO tickets (customer_id, reason, summary) VALUES (1, 'r', 's')")
        conn.execute(
            "INSERT INTO pending_actions (customer_id, kind, payload, expires_at) "
            "VALUES (1, 'refund', '{}', now())"
        )
    load(shop)
    assert _count("tickets") == _count("pending_actions") == 0


def test_the_shop_date_is_the_seed_date(shop: Dataset) -> None:
    assert db.store_today() == shop.today == date(2026, 12, 12)


def test_dates_and_money_come_back_unchanged(shop: Dataset) -> None:
    order = next(o for o in shop.orders if o.id == shop.edge_cases["window_last_day"])
    row = db.fetch_one("SELECT * FROM orders WHERE id = %s", (order.id,))
    assert row == order.model_dump()


def test_a_second_refund_for_one_order_is_rejected(shop: Dataset) -> None:
    order_id = shop.edge_cases["already_refunded"]
    with pytest.raises(psycopg.errors.UniqueViolation), db.transaction() as conn:
        conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, created_on) "
            "VALUES (%s, 1, 'again', '2026-12-12')",
            (order_id,),
        )


def test_an_error_rolls_the_whole_transaction_back(shop: Dataset) -> None:
    with pytest.raises(RuntimeError), db.transaction() as conn:
        conn.execute("INSERT INTO tickets (customer_id, reason, summary) VALUES (1, 'r', 's')")
        raise RuntimeError("boom")
    assert _count("tickets") == 0


def test_vectors_survive_a_round_trip(database: None) -> None:
    vector = np.arange(384, dtype=np.float32) / 384
    row = db.fetch_one("SELECT %s::vector AS v", (vector,))
    assert row is not None
    assert np.allclose(row["v"].to_numpy(), vector)


def test_a_connection_that_the_server_closed_is_replaced(database: None) -> None:
    """A hosted database that goes to sleep drops its connections."""
    db.get_pool().wait()
    others = "FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
    with psycopg.connect(TEST_DATABASE_URL, autocommit=True) as server:
        server.execute(f"SELECT pg_terminate_backend(pid) {others}")
        while server.execute(f"SELECT 1 {others}").fetchone():
            time.sleep(0.05)
    assert db.fetch_one("SELECT 1 AS alive") == {"alive": 1}
