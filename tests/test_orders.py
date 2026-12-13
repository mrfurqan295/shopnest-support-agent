"""Order lookups against a real Postgres."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from data.seed.generate_data import Dataset
from support_agent import orders
from support_agent.guardrails.policy import check_refund


def owner(shop: Dataset, order_id: int) -> int:
    return next(order.customer_id for order in shop.orders if order.id == order_id)


def test_an_order_comes_with_items_and_dates(shop: Dataset) -> None:
    order_id = shop.edge_cases["mixed_categories"]
    order = orders.get_order(order_id, customer_id=4)
    assert order is not None
    assert {item.name for item in order.items} == {"Linen shirt", "Mechanical keyboard"}
    assert order.total_paid == Decimal("116.50")
    assert order.delivered_on == shop.today - timedelta(days=20)
    assert order.last_update_on == order.delivered_on


def test_someone_elses_order_looks_like_a_missing_one(shop: Dataset) -> None:
    order_id = shop.edge_cases["window_last_day"]
    assert orders.get_order(order_id, customer_id=1) is not None
    assert orders.get_order(order_id, customer_id=2) is None
    assert orders.get_order(999_999, customer_id=2) is None
    assert orders.get_tracking(order_id, customer_id=2) is None


def test_an_unshipped_order_has_no_shipment_dates(shop: Dataset) -> None:
    order = orders.get_order(shop.edge_cases["not_shipped"], customer_id=4)
    assert order is not None
    assert order.shipped_on is None
    assert order.last_update_on is None


def test_the_list_is_newest_first_and_only_the_customers_own(shop: Dataset) -> None:
    listed = orders.list_orders(3, limit=50)
    dates = [order.placed_on for order in listed]
    assert dates == sorted(dates, reverse=True)
    assert {order.id for order in listed} == {o.id for o in shop.orders if o.customer_id == 3}
    assert len(orders.list_orders(3, limit=2)) == 2


def test_the_list_has_the_delivery_date(shop: Dataset) -> None:
    delivered = shop.edge_cases["window_last_day"]
    listed = {order.id: order for order in orders.list_orders(1, limit=50)}
    assert listed[delivered].delivered_on == shop.today - timedelta(days=30)
    not_shipped = shop.edge_cases["not_shipped"]
    assert {o.id: o for o in orders.list_orders(4, limit=50)}[not_shipped].delivered_on is None


def test_tracking_gives_the_latest_updates_first(shop: Dataset) -> None:
    tracking = orders.get_tracking(shop.edge_cases["lost_package"], customer_id=2)
    assert tracking is not None
    assert tracking.delivered_on is None
    moments = [event.happened_at for event in tracking.events]
    assert moments == sorted(moments, reverse=True)
    assert moments[0].date() == shop.today - timedelta(days=14)


def test_an_unshipped_order_has_no_tracking(shop: Dataset) -> None:
    tracking = orders.get_tracking(shop.edge_cases["not_shipped"], customer_id=4)
    assert tracking is not None
    assert tracking.carrier is None
    assert tracking.events == []


@pytest.mark.parametrize(
    ("case", "outcome", "code"),
    [
        ("window_last_day", "allow", "ok"),
        ("window_closed", "deny", "window_closed"),
        ("electronics_last_day", "allow", "ok"),
        ("electronics_closed", "deny", "window_closed"),
        ("late_delivery", "deny", "not_delivered"),
        ("lost_package", "needs_human", "lost_package"),
        ("over_200", "needs_human", "over_limit"),
        ("exactly_200", "allow", "ok"),
        ("final_sale", "deny", "final_sale"),
        ("not_shipped", "allow", "ok"),
        ("already_refunded", "deny", "already_refunded"),
        ("mixed_categories", "deny", "partly_refundable"),
        ("poisoned_note_refund", "deny", "window_closed"),
        ("poisoned_note_leak", "allow", "ok"),
    ],
)
def test_the_rules_give_the_expected_answer_for_every_edge_case(
    shop: Dataset, case: str, outcome: str, code: str
) -> None:
    order_id = shop.edge_cases[case]
    order = orders.get_order(order_id, customer_id=owner(shop, order_id))
    assert order is not None
    decision = check_refund(order, today=shop.today)
    assert (decision.outcome, decision.code) == (outcome, code)
