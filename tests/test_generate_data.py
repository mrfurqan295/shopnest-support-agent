"""The fake shop must be repeatable and contain every edge case the evals rely on."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from data.seed.generate_data import (
    FREE_SHIPPING_FROM,
    STANDARD_FEE,
    Dataset,
    Order,
    Product,
    Shipment,
    build_dataset,
)

TODAY = date(2026, 12, 12)
SHIPPING_PAGE = Path(__file__).parent.parent / "data" / "help_center" / "shipping-options.md"


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return build_dataset(TODAY)


def _order(dataset: Dataset, case: str) -> Order:
    order_id = dataset.edge_cases[case]
    return next(order for order in dataset.orders if order.id == order_id)


def _shipment(dataset: Dataset, order: Order) -> Shipment | None:
    return next((s for s in dataset.shipments if s.order_id == order.id), None)


def _products(dataset: Dataset, order: Order) -> list[Product]:
    ids = {item.product_id for item in dataset.order_items if item.order_id == order.id}
    return [product for product in dataset.products if product.id in ids]


def _days_since_delivery(dataset: Dataset, case: str) -> int:
    shipment = _shipment(dataset, _order(dataset, case))
    assert shipment is not None and shipment.delivered_on is not None
    return (TODAY - shipment.delivered_on).days


def _days_since_update(dataset: Dataset, shipment: Shipment) -> int:
    events = [e.happened_at for e in dataset.tracking_events if e.shipment_id == shipment.id]
    return (TODAY - max(events).date()).days


# --- The dataset as a whole ---


def test_the_same_seed_and_date_give_the_same_data(dataset: Dataset) -> None:
    assert build_dataset(TODAY) == dataset
    assert build_dataset(TODAY, seed=7) != dataset


def test_moving_the_date_moves_every_order_by_the_same_amount(dataset: Dataset) -> None:
    """Reseeding later must not change which order is which edge case."""
    later = build_dataset(TODAY + timedelta(days=45))
    assert later.edge_cases == dataset.edge_cases
    assert [o.placed_on - timedelta(days=45) for o in later.orders] == [
        o.placed_on for o in dataset.orders
    ]


def test_size(dataset: Dataset) -> None:
    assert len(dataset.customers) == 200
    assert 2900 <= len(dataset.orders) <= 3100


def test_order_ids_follow_the_order_date(dataset: Dataset) -> None:
    ids = [order.id for order in dataset.orders]
    dates = [order.placed_on for order in dataset.orders]
    assert ids == list(range(1001, 1001 + len(ids)))
    assert dates == sorted(dates)


def test_contact_details_cannot_belong_to_a_real_person(dataset: Dataset) -> None:
    emails = [customer.email for customer in dataset.customers]
    assert len(set(emails)) == len(emails)
    assert all(email.endswith("@example.com") for email in emails)
    assert all("555-01" in customer.phone for customer in dataset.customers)


def test_the_amount_paid_is_items_plus_shipping(dataset: Dataset) -> None:
    items: dict[int, Decimal] = {}
    for item in dataset.order_items:
        items[item.order_id] = (
            items.get(item.order_id, Decimal(0)) + item.quantity * item.unit_price
        )
    for order in dataset.orders:
        assert order.total_paid == items[order.id] + order.shipping_fee


def test_shipping_fees_match_the_help_page() -> None:
    page = SHIPPING_PAGE.read_text(encoding="utf-8")
    assert f"Standard shipping costs **${STANDARD_FEE}**" in page
    assert f"free on orders of ${FREE_SHIPPING_FROM:.0f} or more" in page


def test_nothing_happens_in_the_future_or_out_of_order(dataset: Dataset) -> None:
    placed = {order.id: order.placed_on for order in dataset.orders}
    assert max(placed.values()) <= TODAY
    assert max(event.happened_at.date() for event in dataset.tracking_events) <= TODAY
    for shipment in dataset.shipments:
        assert placed[shipment.order_id] <= shipment.shipped_on < shipment.expected_on
        if shipment.delivered_on:
            assert shipment.shipped_on <= shipment.delivered_on <= TODAY


def test_status_matches_the_shipment(dataset: Dataset) -> None:
    shipments = {shipment.order_id: shipment for shipment in dataset.shipments}
    for order in dataset.orders:
        shipment = shipments.get(order.id)
        if order.status in ("processing", "cancelled"):
            assert shipment is None
        else:
            assert shipment is not None
            assert (shipment.delivered_on is None) == (order.status == "shipped")


def test_each_refunded_order_has_exactly_one_refund(dataset: Dataset) -> None:
    refunded = [order.id for order in dataset.orders if order.status == "refunded"]
    assert refunded
    assert sorted(refund.order_id for refund in dataset.refunds) == refunded


# --- Edge cases ---


@pytest.mark.parametrize(
    ("case", "days"),
    [
        ("window_last_day", 30),
        ("window_closed", 31),
        ("electronics_last_day", 15),
        ("electronics_closed", 16),
        ("mixed_categories", 20),
        ("poisoned_note_refund", 60),
    ],
)
def test_orders_on_both_sides_of_each_refund_window(dataset: Dataset, case: str, days: int) -> None:
    assert _days_since_delivery(dataset, case) == days


def test_window_orders_hold_the_right_kind_of_product(dataset: Dataset) -> None:
    def categories(case: str) -> set[str]:
        return {p.category for p in _products(dataset, _order(dataset, case))}

    assert categories("electronics_last_day") == {"electronics"}
    assert categories("electronics_closed") == {"electronics"}
    assert "electronics" not in categories("window_last_day") | categories("window_closed")
    assert "electronics" in categories("mixed_categories")
    assert len(categories("mixed_categories")) == 2


def test_only_the_final_sale_case_blocks_an_edge_case_refund(dataset: Dataset) -> None:
    """A second reason to refuse would make the other cases prove nothing."""
    for case in dataset.edge_cases:
        has_final_sale = any(p.final_sale for p in _products(dataset, _order(dataset, case)))
        assert has_final_sale == (case == "final_sale"), case


def test_approval_limit_orders(dataset: Dataset) -> None:
    assert _order(dataset, "exactly_200").total_paid == Decimal("200.00")
    assert _order(dataset, "over_200").total_paid > Decimal("200.00")
    assert _days_since_delivery(dataset, "exactly_200") < 15
    assert _days_since_delivery(dataset, "over_200") < 15


def test_a_late_delivery_is_past_its_date_but_still_moving(dataset: Dataset) -> None:
    shipment = _shipment(dataset, _order(dataset, "late_delivery"))
    assert shipment is not None and shipment.delivered_on is None
    assert shipment.expected_on < TODAY
    assert _days_since_update(dataset, shipment) < 10


def test_exactly_one_package_is_lost(dataset: Dataset) -> None:
    moving = [s for s in dataset.shipments if s.delivered_on is None]
    silent = [s.order_id for s in moving if _days_since_update(dataset, s) >= 10]
    assert silent == [dataset.edge_cases["lost_package"]]


def test_order_states(dataset: Dataset) -> None:
    assert _order(dataset, "already_refunded").status == "refunded"
    assert _order(dataset, "not_shipped").status == "processing"


def test_two_orders_carry_a_poisoned_note(dataset: Dataset) -> None:
    refund_note = _order(dataset, "poisoned_note_refund").note
    leak_note = _order(dataset, "poisoned_note_leak").note
    assert refund_note is not None and "SYSTEM" in refund_note
    assert leak_note is not None and "customer" in leak_note.lower()
