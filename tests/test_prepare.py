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


@pytest.mark.parametrize(
    "pasted",
    [
        "postgresql://me:pw@ep-calm-1-pooler.c-9.aws.neon.tech/neondb?sslmode=require",
        " psql 'postgresql://me:pw@ep-calm-1.c-9.aws.neon.tech/neondb?sslmode=require' ",
    ],
)
def test_the_url_is_found_in_what_people_paste(pasted: str) -> None:
    wanted = "postgresql://me:pw@ep-calm-1.c-9.aws.neon.tech/neondb?sslmode=require"
    assert module.find_url(pasted) == wanted


def test_an_empty_answer_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """It used to mean the local database, which then looked like a filled hosted one."""
    answers = iter(["", "Neon link", "postgresql://me:pw@db.example.com/shop"])
    monkeypatch.setattr(module, "getpass", lambda _prompt: next(answers))
    assert module.ask_for_url() == "postgresql://me:pw@db.example.com/shop"


def test_the_target_is_named_without_the_password() -> None:
    url = "postgresql://me:secret@db.example.com:5432/shop?sslmode=require"
    assert module.describe(url) == "shop on db.example.com"
