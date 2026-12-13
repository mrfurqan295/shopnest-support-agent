"""Filling an empty database, without touching one that is in use."""

from __future__ import annotations

import pytest

from data.seed import prepare as module
from data.seed.generate_data import Dataset
from support_agent import db


@pytest.fixture
def no_chunks(shop: Dataset, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Nothing to search yet. Returns what prepare() loads."""
    loaded: list[str] = []
    with db.transaction() as conn:
        conn.execute("DELETE FROM help_chunks")
        conn.execute("DELETE FROM catalog")
    monkeypatch.setattr(module, "build_index", lambda: loaded.append("pages") or 69)
    monkeypatch.setattr(module, "load_catalog", lambda: loaded.append("products") or 10_000)
    return loaded


def test_existing_data_is_left_alone(no_chunks: list[str], shop: Dataset) -> None:
    order_id = shop.edge_cases["window_last_day"]
    with db.transaction() as conn:
        conn.execute("UPDATE orders SET status = 'refunded' WHERE id = %s", (order_id,))
    module.prepare()
    row = db.fetch_one("SELECT status FROM orders WHERE id = %s", (order_id,))
    assert row == {"status": "refunded"}
    assert no_chunks == ["products", "pages"]


def test_an_empty_shop_is_filled(
    no_chunks: list[str], dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    with db.transaction() as conn:
        conn.execute("TRUNCATE customers, products CASCADE")
    monkeypatch.setattr(module, "build_dataset", lambda _today: dataset)
    module.prepare()
    row = db.fetch_one("SELECT count(*) AS orders FROM orders")
    assert row == {"orders": len(dataset.orders)}
