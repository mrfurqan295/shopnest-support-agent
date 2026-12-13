"""Filling an empty database, without touching one that is in use."""

from __future__ import annotations

import pytest

from data.seed import prepare as module
from data.seed.generate_data import Dataset
from support_agent import db


@pytest.fixture
def no_chunks(shop: Dataset) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM help_chunks")


def test_existing_data_is_left_alone(
    no_chunks: None, shop: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_id = shop.edge_cases["window_last_day"]
    with db.transaction() as conn:
        conn.execute("UPDATE orders SET status = 'refunded' WHERE id = %s", (order_id,))
    built = []
    monkeypatch.setattr(module, "build_index", lambda: built.append(1) or 69)
    module.prepare()
    row = db.fetch_one("SELECT status FROM orders WHERE id = %s", (order_id,))
    assert row == {"status": "refunded"}
    assert built == [1]


def test_an_empty_shop_is_filled(
    no_chunks: None, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    with db.transaction() as conn:
        conn.execute("TRUNCATE customers, products CASCADE")
    monkeypatch.setattr(module, "build_index", lambda: 69)
    monkeypatch.setattr(module, "build_dataset", lambda _today: dataset)
    module.prepare()
    row = db.fetch_one("SELECT count(*) AS orders FROM orders")
    assert row == {"orders": len(dataset.orders)}
