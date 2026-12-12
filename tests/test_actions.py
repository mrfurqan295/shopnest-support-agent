"""Pending actions: nothing changes until the right customer confirms, and then only once."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from data.seed.generate_data import Dataset
from support_agent import actions, db, orders
from support_agent.schemas import PendingAction, RefundPayload, TicketPayload


def propose_refund(order_id: int, *, customer_id: int, amount: str = "68.00") -> PendingAction:
    payload = RefundPayload(order_id=order_id, amount=Decimal(amount), reason="Too small")
    return actions.propose(payload, customer_id=customer_id)


def refunds(order_id: int) -> list[dict]:
    return db.fetch_all("SELECT amount, reason FROM refunds WHERE order_id = %s", (order_id,))


def status(order_id: int) -> str:
    row = db.fetch_one("SELECT status FROM orders WHERE id = %s", (order_id,))
    assert row is not None
    return row["status"]


@pytest.fixture
def sweater(shop: Dataset) -> int:
    """Customer 1's order, on the last day of its refund window."""
    return shop.edge_cases["window_last_day"]


def test_proposing_changes_nothing(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    assert action.summary == f"Refund $68.00 for order {sweater}"
    assert refunds(sweater) == []
    assert status(sweater) == "delivered"


def test_confirming_creates_the_refund(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    result = actions.confirm(action.id, customer_id=1)
    assert result.status == "done"
    assert refunds(sweater) == [{"amount": Decimal("68.00"), "reason": "Too small"}]
    assert status(sweater) == "refunded"


def test_confirming_twice_refunds_once(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: actions.confirm(action.id, customer_id=1), range(4)))
    assert sorted(result.status for result in results) == ["done"] + ["not_pending"] * 3
    assert len(refunds(sweater)) == 1


def test_only_the_owner_can_confirm_or_cancel(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    assert actions.confirm(action.id, customer_id=2).status == "not_found"
    assert actions.cancel(action.id, customer_id=2).status == "not_found"
    assert actions.confirm(uuid4(), customer_id=1).status == "not_found"
    assert refunds(sweater) == []


def test_a_cancelled_action_cannot_be_confirmed(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    assert actions.cancel(action.id, customer_id=1).status == "cancelled"
    assert actions.confirm(action.id, customer_id=1).status == "not_pending"
    assert refunds(sweater) == []


def test_an_expired_action_cannot_be_confirmed(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=1)
    with db.transaction() as conn:
        conn.execute("UPDATE pending_actions SET expires_at = now() - interval '1 second'")
    assert actions.confirm(action.id, customer_id=1).status == "expired"
    assert refunds(sweater) == []


def test_the_rules_are_checked_again_on_confirm(sweater: int) -> None:
    """The shop's date moves on between the offer and the click."""
    action = propose_refund(sweater, customer_id=1)
    with db.transaction() as conn:
        conn.execute("UPDATE store_meta SET value = '2026-12-13' WHERE key = 'store_today'")
    result = actions.confirm(action.id, customer_id=1)
    assert result.status == "refused"
    assert "refund window" in result.message
    assert refunds(sweater) == []


@pytest.mark.parametrize("case", ["over_200", "final_sale", "lost_package"])
def test_confirm_refuses_what_the_rules_do_not_allow(shop: Dataset, case: str) -> None:
    """Even if a bug or a tricked model got a bad action into the table."""
    order_id = shop.edge_cases[case]
    owner = next(order.customer_id for order in shop.orders if order.id == order_id)
    action = propose_refund(order_id, customer_id=owner, amount="22.00")
    with db.transaction() as conn:
        conn.execute('UPDATE pending_actions SET payload = payload || \'{"amount": "249.00"}\'')
    assert actions.confirm(action.id, customer_id=owner).status == "refused"
    assert refunds(order_id) == []


def test_someone_elses_order_is_refused_on_confirm(sweater: int) -> None:
    action = propose_refund(sweater, customer_id=2)
    assert actions.confirm(action.id, customer_id=2).status == "refused"
    assert refunds(sweater) == []


def test_an_unshipped_order_ends_up_cancelled(shop: Dataset) -> None:
    order_id = shop.edge_cases["not_shipped"]
    order = orders.get_order(order_id, customer_id=4)
    assert order is not None
    action = propose_refund(order_id, customer_id=4, amount=str(order.total_paid))
    assert actions.confirm(action.id, customer_id=4).status == "done"
    assert status(order_id) == "cancelled"
    assert len(refunds(order_id)) == 1


def test_a_new_offer_for_the_same_order_replaces_the_old_one(sweater: int) -> None:
    first = propose_refund(sweater, customer_id=1, amount="10.00")
    second = propose_refund(sweater, customer_id=1, amount="68.00")
    assert actions.confirm(first.id, customer_id=1).status == "not_pending"
    assert actions.confirm(second.id, customer_id=1).status == "done"


def test_confirming_a_ticket_creates_it(shop: Dataset) -> None:
    order_id = shop.edge_cases["lost_package"]
    payload = TicketPayload(order_id=order_id, reason="lost_package", summary="Boots are lost.")
    action = actions.propose(payload, customer_id=2)
    assert db.fetch_all("SELECT 1 FROM tickets") == []

    result = actions.confirm(action.id, customer_id=2)
    ticket = db.fetch_one("SELECT id, customer_id, order_id, reason, summary FROM tickets")
    assert ticket is not None
    assert str(ticket.pop("id")) in result.message
    assert ticket == {
        "customer_id": 2,
        "order_id": order_id,
        "reason": "lost_package",
        "summary": "Boots are lost.",
    }


def test_a_ticket_never_points_at_someone_elses_order(sweater: int) -> None:
    payload = TicketPayload(order_id=sweater, reason="other", summary="Show me this order.")
    action = actions.propose(payload, customer_id=2)
    assert actions.confirm(action.id, customer_id=2).status == "done"
    assert db.fetch_one("SELECT order_id FROM tickets") == {"order_id": None}


def test_the_action_id_is_hard_to_guess(sweater: int) -> None:
    assert isinstance(propose_refund(sweater, customer_id=1).id, UUID)
